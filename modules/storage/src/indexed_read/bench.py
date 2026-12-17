"""Dedicated offline worker. Import in __mp_main__ also installs the adapter in spawned workers."""
import os, json, sys, inspect, hashlib
from pathlib import Path
MODE=os.environ.get('EXP15_MODE','test')
ROOT=Path(os.environ.get('EXP15_OUT','.'))

def write(name,obj):
    p=ROOT/name
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    t.replace(p)

def load_steps(torch,device):
    record=torch.load(os.environ['EXP15_SCALE'],map_location='cpu',weights_only=True)['layers']
    result={}
    for code in ('k','v'):
        layers=[]
        for i in range(28):
            row=record[str(i)] if isinstance(record,dict) and str(i) in record else record[i]
            v=row[code+'_absmax'].float().squeeze()
            if tuple(v.shape)==(128,4):v=v.T
            if tuple(v.shape)!=(4,128) or not torch.isfinite(v).all() or (v<=0).any():
                raise ValueError(f'Invalid scale at layer {i}')
            layers.append(v)
        result[code]=torch.stack(layers).to(device)/127.
    return result

import time,statistics,threading,subprocess,random,importlib.metadata as md
NATIVE=MODE=='native'
INTEGER=MODE in ('full','pair','active')
if INTEGER:import kv_ops
# The benchmark uses TP=1, no overlap, no graph, and eager Triton attention.
PAIR=MODE in ('pair','active')
ACTIVE=MODE=='active'
_context=threading.local()

def attach_decode(backend,torch):
    original=backend.forward_decode
    if getattr(original,'_exp15_marker',False):return
    import functools
    argspec=list(inspect.signature(original).parameters)
    index=argspec.index('forward_batch')-1 if 'forward_batch' in argspec else 4
    @functools.wraps(original)
    def decode(self,*args,**kwargs):
        meta=self.forward_metadata
        positions=getattr(meta,'kv_indices',None)
        if not isinstance(positions,torch.Tensor) or positions.ndim!=1 or positions.dtype not in (torch.int32,torch.int64) or not positions.is_cuda or not positions.is_contiguous():
            raise RuntimeError('Expected flat Triton KV indices in eager decode. Metadata fields: '+str(list(vars(meta))))
        batch=kwargs.get('forward_batch')
        if batch is None:
            batch=args[index] if len(args)>index else None
        n=getattr(batch,'seq_lens_sum',None)
        if not isinstance(n,int) or not 0<n<=positions.numel():
            raise RuntimeError('Cannot confirm exact number of live slots: '+str((type(n),positions.shape)))
        if n!=positions.numel():positions=positions[:n]
        if getattr(_context,'state',None) is not None:raise RuntimeError('Nested decode unsupported')
        state=[positions,None,None,0,getattr(meta,'kv_indptr',None),getattr(batch,'batch_size',-1)]
        _context.state=state
        try:
            result=original(self,*args,**kwargs)
            if state[3]!=3:raise RuntimeError('Expected both K and V reads in each decode layer')
            return result
        finally:
            _context.state=None
    decode._exp15_marker=True
    backend.forward_decode=decode

def paired_get(pool,idx,code,state,torch):
    pos=state[0]
    if state[1] is None:
        k,v=pool.k_buffer[idx],pool.v_buffer[idx]
        if pos.device!=k.device or pos.numel()>k.shape[0]:raise RuntimeError('Incompatible KV indices')
        ks,vs=pool._xsteps['k'][idx],pool._xsteps['v'][idx]
        out=kv_ops.read_pair(k,v,ks,vs,pos,ACTIVE)
        state[1]=idx
        state[2]=out
        if not pool._pair_ready:
            ptr=state[4]
            if not isinstance(ptr,torch.Tensor) or int(ptr[state[5]].item())!=pos.numel():raise RuntimeError('KV pointer count mismatch')
            loc=pos.long()
            if loc.min().item()<0 or loc.max().item()>=k.shape[0] or loc.unique().numel()!=loc.numel():
                raise RuntimeError('Expected distinct in-range KV indices')
            for got,src,step in zip(out,(k,v),(ks,vs)):
                ref=(src.index_select(0,loc).float()*step).bfloat16()
                if not torch.equal(got.index_select(0,loc),ref):raise RuntimeError('Live decode KV mismatch')
            pool._pair_mask|=1<<idx
            if pool._pair_mask==(1<<28)-1:
                write(MODE+'_live.json',dict(pid=os.getpid(),layers=28,slots=pos.numel(),indexed=ACTIVE,matched=True))
                pool._pair_ready=True
    if state[1]!=idx:raise RuntimeError('Unexpected multi-layer decode')
    j=int(code=='v')
    state[3]|=1<<j
    return state[2][j]

def attach(cls,torch):
    if getattr(cls,'_exp15_attached',False):return
    init=cls.__init__
    sig=inspect.signature(init)
    dtype=torch.int8 if INTEGER else torch.bfloat16
    original={n:getattr(cls,n) for n in ('get_key_buffer','get_value_buffer')}
    def setup(self,*args,**kwargs):
        bound=sig.bind(self,*args,**kwargs)
        bound.apply_defaults()
        if bound.arguments['dtype']!=torch.bfloat16:raise ValueError('BF16 required')
        bound.arguments['dtype']=dtype
        init(*bound.args,**bound.kwargs)
        raw=list(self.k_buffer)+list(self.v_buffer)
        if len(raw)!=56 or any(t.dtype!=dtype or tuple(t.shape[1:])!=(4,128) for t in raw):
            raise RuntimeError('Unexpected pool layout')
        self._xsteps={} if NATIVE else load_steps(torch,raw[0].device)
        if INTEGER:
            if not all(t.is_contiguous() for t in raw):raise ValueError('Contiguous KV pool required')
            self._xsteps={k:v.contiguous() for k,v in self._xsteps.items()}
        self._xready=True
        self._pair_ready=False
        self._pair_mask=0
        self._xmask=0
        self._xread=[0,0]
        self._xaudited=False
        write(MODE+'_pool.json',dict(pid=os.getpid(),dtype=str(dtype),slots=int(raw[0].shape[0]),
              payload=sum(t.numel()*t.element_size() for t in raw),
              step_bytes=sum(t.numel()*t.element_size() for t in self._xsteps.values())))
    cls.__init__=setup
    if not NATIVE:
        def store(self,layer,loc,cache_k,cache_v,k_scale=None,v_scale=None,layer_id_override=None):
            i=int(layer.layer_id if layer_id_override is None else layer_id_override)
            kv_ops.store(cache_k,cache_v,self._xsteps['k'][i],self._xsteps['v'][i],loc,self.k_buffer[i],self.v_buffer[i])
            if not self._xaudited:self._xmask|=1<<i
        def get(self,i,code):
            idx=int(i)
            if not getattr(self,'_xready',False):
                return original['get_key_buffer' if code=='k' else 'get_value_buffer'](self,i)
            buf=(self.k_buffer if code=='k' else self.v_buffer)[idx]
            if not self._xaudited:
                self._xread[int(code=='v')]|=1<<idx
                if self._xmask==self._xread[0]==self._xread[1]==(1<<28)-1:
                    write(MODE+'_coverage.json',dict(write=28,read_k=28,read_v=28,pid=os.getpid()))
                    self._xaudited=True
            if PAIR:
                state=getattr(_context,'state',None)
                if state is not None:return paired_get(self,idx,code,state,torch)
            return kv_ops.read(buf,self._xsteps[code][idx])
        def key(self,layer_id):return get(self,layer_id,'k')
        def value(self,layer_id):return get(self,layer_id,'v')
        def pair(self,layer_id):return key(self,layer_id),value(self,layer_id)
        cls.set_kv_buffer=store
        cls.get_key_buffer=key
        cls.get_value_buffer=value
        cls.get_kv_buffer=pair
    cls._exp15_attached=True

class Memory:
    """Out-of-worker driver samples. No device synchronization or CPU tensor copies."""
    def __init__(self,pid):
        self.pid=pid
        self.samples=[]
        self.stop=threading.Event()
        self.thread=None
        self.kind='unavailable'
        try:
            import pynvml as nv
            nv.nvmlInit()
            for i in range(nv.nvmlDeviceGetCount()):
                h=nv.nvmlDeviceGetHandleByIndex(i)
                if pid in [x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(h)]:
                    self.nv=nv;self.h=h;self.kind='worker NVML MiB';break
        except Exception:pass
        if self.kind=='unavailable':
            try:
                import pynvml as nv
                nv.nvmlInit()
                if nv.nvmlDeviceGetCount()==1:
                    self.nv=nv;self.h=nv.nvmlDeviceGetHandleByIndex(0);self.kind='device NVML MiB'
            except Exception:pass
        if self.kind=='unavailable':
            try:
                value=self.smi()
                if value is not None:
                    self.kind='device SMI snapshots MiB'
                    self.samples.append(value)
            except Exception:pass
    def smi(self):
        x=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],timeout=4,text=True).strip().splitlines()
        if len(x)==1:return float(x[0])
    def poll(self):
        while not self.stop.is_set():
            try:
                if self.kind.startswith('worker'):
                    value=next(x.usedGpuMemory for x in self.nv.nvmlDeviceGetComputeRunningProcesses(self.h) if x.pid==self.pid)
                else:value=self.nv.nvmlDeviceGetMemoryInfo(self.h).used
                if value is not None and 0<value<2**45:self.samples.append(value/(2**20))
            except Exception:pass
            self.stop.wait(.1)
    def begin(self):
        if 'NVML' in self.kind:
            self.thread=threading.Thread(target=self.poll,daemon=True)
            self.thread.start()
    def finish(self):
        self.stop.set()
        if self.thread:self.thread.join(timeout=2)
        if 'SMI' in self.kind:
            try:
                val=self.smi()
                if val is not None:self.samples.append(val)
            except Exception:pass
        return {'scope':self.kind,'samples':len(self.samples),'max_mib':max(self.samples) if self.samples else None,
                'median_mib':statistics.median(self.samples) if self.samples else None}

def stream_stats(events,n):
    # Accept both cumulative and delta-style token IDs. Reject an aggregated first chunk.
    if not events:return dict(valid=False,reason='no token events')
    t0,first,first_count=events[0]
    end,last,last_count=events[-1]
    if first_count not in (None,1) or len(first)!=1:return dict(valid=False,reason='coalesced first chunk')
    if last_count is not None and last_count!=n:return dict(valid=False,reason='incomplete stream')
    if len(last)==n and all(tokens==last[:len(tokens)] for t,tokens,c in events):
        ids=last
    else:ids=[v for t,tokens,c in events for v in tokens]
    if len(ids)!=n or end<=t0:return dict(valid=False,reason='ambiguous streaming API')
    return dict(valid=True,ttft_ms=t0,tpot_ms=(end-t0)/(n-1),last_ms=end,output_ids=ids,events=len(events))

def stream_one(engine,ids,n):
    params={'temperature':0.,'max_new_tokens':n,'ignore_eos':True}
    t=time.perf_counter()
    events=[]
    for chunk in engine.generate(input_ids=ids,sampling_params=params,stream=True):
        now=1000*(time.perf_counter()-t)
        if isinstance(chunk,list):chunk=chunk[0] if chunk else {}
        tokens=chunk.get('output_ids') or []
        if tokens:
            c=chunk.get('meta_info',{}).get('completion_tokens')
            events.append((now,list(tokens),c))
    return stream_stats(events,n)

def full(engine,requests,n):
    params={'temperature':0.,'max_new_tokens':n,'ignore_eos':True}
    inp=requests[0] if len(requests)==1 else requests
    start=time.perf_counter()
    out=engine.generate(input_ids=inp,sampling_params=params)
    elapsed=time.perf_counter()-start
    if isinstance(out,dict):out=[out]
    generated=[list(r['output_ids']) for r in out]
    if len(generated)!=len(requests) or not all(len(x)==n for x in generated):raise ValueError('unexpected token count')
    return dict(wall_s=elapsed,output_ids=generated,tokens_s=n*len(requests)/elapsed)

def make_ids(seed,length):
    # Preserve initial chat markers and the answer cue while varying the body length.
    if not seed or length<32:raise ValueError('bad source prompt')
    mid=seed[12:-12]
    if not mid:raise ValueError('prompt too short')
    return seed[:12]+(mid*(1+length//len(mid)))[:length-24]+seed[-12:]

def benchmark(engine,plan):
    rounds=plan['reps'];n=plan['new_tokens']
    pid=read_file(MODE+'_pool.json')['pid']
    rows=[];allow_stream=True
    for index,(length,bs) in enumerate(plan['profiles']):
        ids=[make_ids(x,length) for x in plan['seeds'][:bs]]
        if any(len(row)!=length for row in ids):raise ValueError('Input length changed')
        print(MODE,length,bs,'warming up',flush=True)
        warm=full(engine,ids,n)
        if not NATIVE and not (ROOT/(MODE+'_coverage.json')).exists():raise RuntimeError('Missing 28-layer KV hooks after warmup')
        if PAIR and not (ROOT/(MODE+'_live.json')).exists():raise RuntimeError('No verified decode call after warmup')
        reason=None
        if allow_stream and bs==1:
            try:
                probe=stream_one(engine,ids[0],n)
                if not probe['valid']:reason=probe['reason']
            except (NotImplementedError,TypeError,ValueError,KeyError,AttributeError) as e:
                reason='Stream API '+str(e)[:180];allow_stream=False
        monitor=Memory(pid);monitor.begin()
        trials=[]
        try:
            for rep in range(rounds):
                result=full(engine,ids,n)
                if bs==1 and allow_stream and not reason:
                    st=stream_one(engine,ids[0],n)
                    if st.get('valid') and st['output_ids']!=result['output_ids'][0]:
                        st['valid']=False;st['reason']='streamed IDs differ from non-streaming output'
                    result['stream']=st
                trials.append(result)
        finally:
            mem=monitor.finish()
        rows.append(dict(length=length,batch=bs,output=n,stream_note=reason,trials=trials,memory=mem,
                         repeatable=all(t['output_ids']==warm['output_ids'] for t in trials)))
        write(MODE+'_rows.json',rows)
        print(f'{MODE} {index+1}/{len(plan["profiles"])} | B={bs} input={length} | output tok/s {n*bs*rounds/sum(t["wall_s"] for t in trials):.2f} | memory {mem}',flush=True)

def read_file(name):return json.loads((ROOT/name).read_text())

def main():
    import sglang as sgl
    from sglang.srt.server_args import ServerArgs
    plan=read_file('plan.json')
    opts=plan['config']
    opts['model_path']=os.environ['EXP15_MODEL']
    if 'stream_interval' in inspect.signature(ServerArgs).parameters:opts['stream_interval']=1
    write(MODE+'_config.json',{k:v for k,v in opts.items() if k not in ('host','log_level','model_path')})
    opts.setdefault('log_level','warning')
    print('Starting offline engine',MODE,flush=True)
    engine=sgl.Engine(**opts)
    try:benchmark(engine,plan)
    finally:engine.shutdown()
if MODE in ('native','full','pair','active'):
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    attach(MHATokenToKVPool,torch)
    if PAIR:
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        attach_decode(TritonAttnBackend,torch)
if __name__=='__main__':main()
