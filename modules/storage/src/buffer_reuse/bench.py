"""Dedicated offline worker. Import in __mp_main__ also installs the adapter in spawned workers."""
import mmap,struct,os,json, sys, inspect, hashlib
from pathlib import Path
MODE=os.environ.get('EXP16_MODE','test')
ROOT=Path(os.environ.get('EXP16_OUT','.'))

def write(name,obj):
    p=ROOT/name
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    t.replace(p)

def load_steps(torch,device):
    record=torch.load(os.environ['EXP16_SCALE'],map_location='cpu',weights_only=True)['layers']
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
INTEGER=MODE=='cross'
if INTEGER:import kv_ops
# The benchmark uses TP=1, no overlap, no graph, and eager Triton attention.
PAIR=INTEGER

_context=threading.local()

def attach_decode(backend,torch):
    original=backend.forward_decode
    if getattr(original,'_exp16_marker',False):return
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
    decode._exp16_marker=True
    backend.forward_decode=decode

# The parent sets the command only between synchronous generate calls.
# Read it once per decode step and acknowledge only after all layers ran.
def control():
    with (ROOT/'control.bin').open('r+b') as h:return mmap.mmap(h.fileno(),4096)
def paired_get(pool,idx,code,state,torch):
    pos=state[0]
    if state[1] is None:
        if idx!=pool._next_layer:raise RuntimeError('Unexpected decode layer order')
        pool._next_layer=(idx+1)%28
        if idx==0:
            ticket,mode=struct.unpack_from('<II',pool._ctl,0)
            if mode>3:raise RuntimeError('Invalid mode')
            if ticket!=pool._ticket:
                pool._ticket=ticket
                pool._mode=mode
                pool._steps=pool._total=0
            if mode!=pool._mode:raise RuntimeError('Changed mode within request')
            if pool._stream is None:pool._stream=torch.cuda.current_stream().cuda_stream
            if torch.cuda.current_stream().cuda_stream!=pool._stream:raise RuntimeError('Decode stream changed')
            pool._steps+=1
            pool._total+=pos.numel()
        m=pool._mode
        k,v=pool.k_buffer[idx],pool.v_buffer[idx]
        if pos.device!=k.device or pos.numel()>k.shape[0]:raise RuntimeError('Incompatible KV indices')
        ks,vs=pool._xsteps['k'][idx],pool._xsteps['v'][idx]
        out=kv_ops.read_pair(k,v,ks,vs,pos,bool(m&1),pool._scratch if m&2 else None)
        state[1],state[2]=idx,out
        if pool._masks[m]!=(1<<28)-1 and pool._ticket:
            ptr=state[4]
            if not isinstance(ptr,torch.Tensor) or int(ptr[state[5]].item())!=pos.numel():raise RuntimeError('KV pointer count mismatch')
            loc=pos.long()
            if loc.min().item()<0 or loc.max().item()>=k.shape[0] or loc.unique().numel()!=loc.numel():raise RuntimeError('Invalid slot list')
            for got,src,step in zip(out,(k,v),(ks,vs)):
                ref=(src.index_select(0,loc).float()*step).bfloat16()
                if not torch.equal(got.index_select(0,loc),ref):raise RuntimeError('Live decode mismatch')
            pool._masks[m]|=1<<idx
            if pool._masks[m]==(1<<28)-1:
                write('live_'+str(m)+'.json',dict(mode=m,pid=os.getpid(),layers=28,slots=pos.numel(),matched=True))
        if idx==27:
            struct.pack_into('<IIII',pool._ctl,64,pool._ticket,m,pool._steps,pool._total)
    if state[1]!=idx:raise RuntimeError('Layer mismatch')
    j=int(code=='v')
    state[3]|=1<<j
    return state[2][j]

def attach(cls,torch):
    if getattr(cls,'_exp16_attached',False):return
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
        self._ctl=control()
        self._next_layer=0
        self._ticket=-1
        self._masks=[0]*4
        self._stream=None
        self._scratch=tuple(torch.empty_like(raw[0],dtype=torch.bfloat16) for _ in range(2))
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
    cls._exp16_attached=True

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
    n=plan['new_tokens']
    ctl=control()
    ticket=0
    rows=[]
    for i,(length,bs) in enumerate(plan['profiles']):
        ids=[make_ids(x,length) for x in plan['seeds'][:bs]]
        if len(ids)!=bs or any(len(x)!=length for x in ids):raise ValueError('Input mismatch')
        row=dict(length=length,batch=bs,warm=[],trials=[])
        rows.append(row)
        print('Warming',length,bs,flush=True)
        for block,seq in enumerate([[0,1,2,3]]+plan['orders'][i]):
            for m in seq:
                ticket+=1
                struct.pack_into('<II',ctl,0,ticket,m)
                result=full(engine,ids,n)
                ack,seen,steps,slots=struct.unpack_from('<IIII',ctl,64)
                if ack!=ticket or seen!=m or steps<1:raise RuntimeError(f'Missing decode acknowledgement {ticket}/{m}, got {ack}/{seen}')
                if not (ROOT/('live_'+str(m)+'.json')).exists():raise RuntimeError('Missing layer validation')
                result.update(mode=m,block=block,ticket=ticket,steps=steps,slots=slots)
                row['warm' if not block else 'trials'].append(result)
            write('rows.json',rows)
            print(f'{length} x {bs} | block {block}/{len(plan["orders"][i])} | '+', '.join(plan['names'][m] for m in seq),flush=True)
    ctl.close()

def read_file(name):return json.loads((ROOT/name).read_text())

def main():
    import sglang as sgl
    from sglang.srt.server_args import ServerArgs
    plan=read_file('plan.json')
    opts=plan['config']
    opts['model_path']=os.environ['EXP16_MODEL']
    if 'stream_interval' in inspect.signature(ServerArgs).parameters:opts['stream_interval']=1
    write(MODE+'_config.json',{k:v for k,v in opts.items() if k not in ('host','log_level','model_path')})
    opts.setdefault('log_level','warning')
    print('Starting offline engine',MODE,flush=True)
    engine=sgl.Engine(**opts)
    try:benchmark(engine,plan)
    finally:engine.shutdown()
if MODE=='cross':
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    attach(MHATokenToKVPool,torch)
    if PAIR:
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        attach_decode(TritonAttnBackend,torch)
if __name__=='__main__':main()
