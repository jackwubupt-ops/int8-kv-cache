"""Dedicated offline worker. Import in __mp_main__ also installs the adapter in spawned workers."""
import exp28_policy as policy
import dispatch,watch28
import mmap,struct,os,json, sys, inspect, hashlib
from pathlib import Path
MODE=os.environ.get('EXP28_MODE','test')
ROOT=Path(os.environ.get('EXP28_OUT','.'))

def write(name,obj):
    p=ROOT/name
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    t.replace(p)

def load_steps(torch,device):
    record=torch.load(os.environ['EXP28_SCALE'],map_location='cpu',weights_only=True)['layers']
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
# One Qwen2.5-7B engine, no overlap, no CUDA graphs, all decode calls on a single stream.
FUSED=MODE.startswith('wide')
CAPACITY=dispatch.capacity(MODE) if FUSED or MODE.startswith('native') else 8192
if FUSED:import kv_ops,fusion
_pool=None
def control():
    with (ROOT/'control.bin').open('r+b') as h:return mmap.mmap(h.fileno(),0)

def attach_decode(backend,torch):
    original=backend.forward_decode
    if getattr(original,'_exp28_marker',False):return
    import functools
    @functools.wraps(original)
    def decode(self,q,k,v,layer,forward_batch,save_kv_cache=True,sinks=None):
        pool=_pool
        i=int(layer.layer_id)
        if pool is None or pool._next_layer!=i:raise RuntimeError('Unexpected decode pool or layer order')
        pool._next_layer=(i+1)%28
        batch=forward_batch
        meta=self.forward_metadata
        b=int(batch.batch_size)
        n=batch.seq_lens_sum
        pos=meta.kv_indices
        ptr=meta.kv_indptr
        loc=batch.out_cache_loc
        if i==0:
            ticket,mode,audit,profile=struct.unpack_from('<IIII',pool._ctl,0)
            if ticket!=pool._ticket:
                pool._ticket=ticket;pool._mode=mode;pool._audit=audit;pool._profile=profile
                pool._length,pool._batch=pool._limits['profiles'][profile]
                pool._ns=dispatch.partitions(pool._length,pool._batch,pool._limits['sizes'][profile],CAPACITY)
                if audit:
                    pool._work=pool._arena[:4*28*pool._ns*132].view(4,28,pool._ns,132)
                elif pool._fast_profile!=profile or pool._work.shape[2]!=pool._ns:
                    raise RuntimeError('Missing audit for this profile')
                pool._steps=pool._total=pool._width_sum=0
                pool._checks=[]
            if mode not in (0,2,3) or mode!=pool._mode:raise RuntimeError('Mode changed within a request')
            stream=torch.cuda.current_stream().cuda_stream
            if pool._stream is None:pool._stream=stream
            if stream!=pool._stream:raise RuntimeError('Decode stream changed')
            if not (1<=b<=4 and isinstance(n,int) and 0<n<=min((CAPACITY+1),pos.numel())):raise RuntimeError('Batch shape not supported')
            if pos.ndim!=1 or ptr.ndim!=1 or not pos.is_contiguous() or not ptr.is_contiguous() or not (pos.is_cuda and ptr.is_cuda):raise RuntimeError('Unexpected metadata layout')
            if ptr.dtype not in (torch.int32,torch.int64) or pos.dtype not in (torch.int32,torch.int64):raise RuntimeError('Unexpected metadata dtype')
            pool._steps+=1;pool._total+=n
            if b!=pool._batch:raise RuntimeError('Batch changed within request')
            pool._grid=dispatch.verify_step(pool._length,b,pool._steps,n,pool._ns,CAPACITY)
            pool._width_sum+=pool._grid
            if mode in (2,3) or audit:
                if mode in (2,3) and (pool._fast.batch!=b or pool._fast_profile!=profile):
                    raise RuntimeError('Stale dispatch context')
        if not save_kv_cache or sinks is not None or k is None or v is None:raise RuntimeError('Unsupported attention options')
        if q.numel()!=b*28*128 or q.dtype!=torch.bfloat16 or loc.numel()!=b:raise RuntimeError('Expected Qwen BF16 GQA')
        if pos.numel()!=n:pos=pos[:n]
        ks,vs=pool._exp28_scales[i]
        ki,vi=pool.k_buffer[i],pool.v_buffer[i]
        mode=pool._mode
        if mode==0:
            pool._pair=None;pool._readmask=0;pool._pos=pos;pool._decoding=True;pool._wrote=False
            try:out=original(self,q,k,v,layer,batch,save_kv_cache=save_kv_cache,sinks=sinks)
            finally:pool._decoding=False
            if pool._readmask!=3 or not pool._wrote:raise RuntimeError('Reference bypassed pool')
            if pool._audit and pool._steps==1:
                if i==0:
                    pointer=ptr[:b+1].long()
                    lens=pointer[1:]-pointer[:-1]
                    if int(ptr[0])!=0 or int(ptr[b])!=n or int(lens.min())!=pool._length+1 or int(lens.max())!=pool._length+1 or int(lens.max())>64*pool._ns:
                        raise RuntimeError('Unexpected attention lengths')
                    if pos.min().item()<0 or pos.max().item()>=(CAPACITY+1) or pos.unique().numel()!=n:
                        raise RuntimeError('Invalid or shared slot index')
                    if not torch.equal(pos.index_select(0,pointer[1:]-1).long(),loc.reshape(-1).long()):raise RuntimeError('Latest slot mismatch')
                if abs(float(layer.scaling)-128**(-.5))>1e-6 or float(getattr(layer,'logit_cap',0) or 0)>0:
                    raise RuntimeError('Unexpected attention scale or cap')
                if out.shape[0]!=b or out.numel()!=b*28*128 or out.dtype!=q.dtype:raise RuntimeError('Unexpected SGLang output shape')
                pool._shape=tuple(out.shape[1:])
                if i==0:
                    pool._fast=dispatch.DecodePlan(torch,fusion,pool._work,b,pool._shape)
                    pool._fast_profile=pool._profile
                kd,vd=pool._pair
                for src,scale,buf in ((k,ks,ki),(v,vs,vi)):
                    expected=torch.round(src.reshape(b,4,128).float()/scale).clamp(-127,127).to(torch.int8)
                    if not torch.equal(expected,buf.index_select(0,loc.reshape(-1).long())):raise RuntimeError('Unexpected KV write')
                qq=q.reshape(b,28,128)
                a=fusion.decode(qq,kd,vd,ks,vs,pos,ptr,pool._work,False)
                f=fusion.decode(qq,ki,vi,ks,vs,pos,ptr,pool._work,True)
                ref=fusion.reference(qq,kd,vd,pos,ptr)
                # Untimed first reference step per profile, rerun in reverse order.
                f2=fusion.decode(qq,ki,vi,ks,vs,pos,ptr,pool._work,True)
                a2=fusion.decode(qq,kd,vd,ks,vs,pos,ptr,pool._work,False)
                cached=pool._fast.run(i,qq,ki,vi,ks,vs,pos,ptr,pool._grid)
                exact=torch.equal(cached.reshape_as(f),f)
                if not exact:
                    write('cached_rejected.json',dict(profile=pool._profile,layer=i,error=fusion.error(cached,f)))
                    raise RuntimeError('Cached attention differs from EXP20 implementation')
                chk=dict(parts=pool._ns,grid=pool._grid,cached_exact=exact,slab_bytes=pool._fast.nbytes,layer=i,batch=b,slots=n,identical=torch.equal(a,f),fused_oracle=fusion.error(f,ref),
                         staged_oracle=fusion.error(a,ref),direct=fusion.compare(a,f,ref,pool._limits),
                         repeat_staged=torch.equal(a,a2),repeat_fused=torch.equal(f,f2),
                         sglang_oracle=fusion.error(out,ref),fused_sglang=fusion.error(f,out))
                pool._checks.append(chk)
                reasons=policy.assess(chk,pool._limits)
                if reasons:
                    chk['reasons']=reasons
                    write(MODE+'_rejected.json',pool._checks)
                    raise RuntimeError(f'Layer {i} failed numerical guard: '+str(reasons))
                if i==27:write(MODE+'_live_'+str(pool._profile)+'.json',pool._checks)
        else:
            if pool._shape is None:raise RuntimeError('Missing reference validation')
            pool.set_kv_buffer(layer,loc,k,v)
            if mode==2:
                kd,vd=watch28.span('restore',kv_ops.read_pair,ki,vi,ks,vs,pos,False,pool._scratch)
                out=watch28.span('staged_core',fusion.decode,q.reshape(b,28,128),kd,vd,ks,vs,pos,ptr,pool._work,False).view(b,*pool._shape)
            elif watch28.CURRENT is None:
                out=pool._fast.run(i,q,ki,vi,ks,vs,pos,ptr,pool._grid)
            else:
                out=watch28.span('cached_core',pool._fast.run,i,q,ki,vi,ks,vs,pos,ptr,pool._grid)
        if i==27:struct.pack_into('<IIIII',pool._ctl,64,pool._ticket,mode,pool._steps,pool._total,pool._width_sum)
        return out
    decode._exp28_marker=True
    backend.forward_decode=decode

def attach(cls,torch):
    if getattr(cls,'_exp28_attached',False):return
    orig=cls.__init__
    sig=inspect.signature(orig)
    key,value=cls.get_key_buffer,cls.get_value_buffer
    def init(self,*args,**kwargs):
        global _pool
        bound=sig.bind(self,*args,**kwargs)
        bound.apply_defaults()
        if bound.arguments['dtype']!=torch.bfloat16:raise RuntimeError('Expected BF16 engine')
        bound.arguments['dtype']=torch.int8
        orig(*bound.args,**bound.kwargs)
        raw=list(self.k_buffer)+list(self.v_buffer)
        if len(raw)!=56 or any(t.dtype!=torch.int8 or tuple(t.shape)!=((CAPACITY+1),4,128) or not t.is_contiguous() for t in raw):
            raise RuntimeError('Unexpected pool layout')
        if _pool is not None:raise RuntimeError('Single pool required')
        device=raw[0].device
        steps=load_steps(torch,device)
        self._exp28_scales=[(steps['k'][i].contiguous(),steps['v'][i].contiguous()) for i in range(28)]
        self._ctl=control();self._stream=None;self._ticket=-1;self._shape=None
        self._next_layer=0;self._decoding=False;self._limits=read_file('plan.json')
        self._scratch=tuple(torch.empty_like(raw[0],dtype=torch.bfloat16) for _ in range(2))
        self._arena=fusion.workspace(device,128).view(-1)
        self._work=None;self._fast_profile=-1
        _pool=self
        write(MODE+'_pool.json',dict(scale_bytes=sum(t.numel()*t.element_size() for t in steps.values()),pid=os.getpid(),slots=(CAPACITY+1),layers=28,dtype='torch.int8',
            kv_bytes=sum(t.numel()*t.element_size() for t in raw),work_bytes=self._arena.numel()*4,
            scratch_bytes=sum(t.numel()*t.element_size() for t in self._scratch)))
    def store(self,layer,loc,cache_k,cache_v,k_scale=None,v_scale=None,layer_id_override=None):
        i=int(layer.layer_id if layer_id_override is None else layer_id_override)
        ks,vs=self._exp28_scales[i]
        kv_ops.store(cache_k,cache_v,ks,vs,loc,self.k_buffer[i],self.v_buffer[i])
        if self._decoding:self._wrote=True
    def get(self,i,j):
        if not hasattr(self,'_exp28_scales'):return (key if j==0 else value)(self,i)
        i=int(i)
        if self._decoding:
            if not self._wrote:raise RuntimeError('KV read before write')
            if self._pair is None:
                self._pair=kv_ops.read_pair(self.k_buffer[i],self.v_buffer[i],*self._exp28_scales[i],self._pos,False,self._scratch)
            self._readmask|=1<<j
            return self._pair[j]
        return kv_ops.read((self.k_buffer if j==0 else self.v_buffer)[i],self._exp28_scales[i][j])
    cls.__init__=init
    cls.set_kv_buffer=store
    cls.get_key_buffer=lambda self,layer_id:get(self,layer_id,0)
    cls.get_value_buffer=lambda self,layer_id:get(self,layer_id,1)
    cls.get_kv_buffer=lambda self,layer_id:(get(self,layer_id,0),get(self,layer_id,1))
    cls._exp28_attached=True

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

def native_observer(cls):
    # Leave the original BF16 cache, attention dispatch and CUDA kernels untouched.
    init=cls.__init__
    if getattr(init,'_exp28_observed',False):return
    import functools
    @functools.wraps(init)
    def setup(self,*args,**kwargs):
        init(self,*args,**kwargs)
        arrays=[*self.k_buffer,*self.v_buffer]
        if len(arrays)!=56 or any(t.dtype!=torch.bfloat16 or tuple(t.shape)!=((CAPACITY+1),4,128) for t in arrays):
            raise RuntimeError('Unexpected native KV layout')
        write(MODE+'_pool.json',dict(pid=os.getpid(),dtype='torch.bfloat16',slots=(CAPACITY+1),layers=28,
            kv_bytes=sum(t.numel()*t.element_size() for t in arrays),work_bytes=0,scratch_bytes=0,scale_bytes=0))
    setup._exp28_observed=True
    cls.__init__=setup

def benchmark(engine,plan):
    import protocol28 as proto
    from statistics import mean
    ctl=control()
    seq=0
    rnd=int(MODE[-1])
    base=3 if FUSED else 1
    indices=plan['perf_indices'][:]
    if rnd%2==0:indices.reverse()
    # Dedicated optional launches use only EXP28 shapes.
    if rnd>4:indices=[0,1]
    if rnd==1:indices.extend([10,11,12])
    tok=None
    if rnd==1:
        from transformers import AutoTokenizer
        path=Path(os.environ['EXP28_MODEL'])
        tok=AutoTokenizer.from_pretrained(str(path),trust_remote_code=False,local_files_only=True)
        stop=json.loads((path/'generation_config.json').read_text())['eos_token_id']
        eos=sorted(set(stop if isinstance(stop,list) else [stop])|{tok.eos_token_id})
    def call(ids,n,m,tag=0,stream=False):
        nonlocal seq
        seq+=1
        struct.pack_into('<IIII',ctl,0,seq,m,int(m==0),i)
        struct.pack_into('<IIIII',ctl,64,0,0,0,0,0)
        struct.pack_into('<IIIII',ctl,128,seq,tag,n,i,m)
        struct.pack_into('<II',ctl,160,0,0)
        try:
            if stream:
                return stream_first(engine,ids,n)
            val=full(engine,[x[:] for x in ids],n)
        finally:struct.pack_into('<IIIII',ctl,128,0,0,0,0,0)
        val.update(ticket=seq,mode=m,n=n)
        if FUSED and n>1:
            ack=list(struct.unpack_from('<IIIII',ctl,64))
            if ack!=[seq,m]+proto.schedule(l,b,n,ns):raise RuntimeError(f'Bad schedule at {i} {n} {ack}')
            val.update(ack=ack)
        if tag in (1,2):
            reply,size=struct.unpack_from('<II',ctl,160)
            if reply!=seq or not 0<size<=len(ctl)-256:
                raise RuntimeError('No ModelRunner.forward trace. Check the SGLang interface.')
            trace=json.loads(ctl[256:256+size])
            if (trace['ticket'],trace['profile'])!=(seq,i):raise RuntimeError('Trace mismatch')
            val.update(trace=trace,stats=proto.trace_stats(trace,n,b,tag,m))
        return val
    rows=[];answers=[]
    for i in indices:
        l,b,n=proto.spec(plan,i);ns=plan['parts'][i]
        print(f'EXP28 {MODE} | {l} x {b} + {n} | {"retrieval" if i>=10 else "benchmark"}',flush=True)
        ids=proto.perf_inputs(plan,i)
        guard=call(ids,3,0)
        if FUSED and not (ROOT/f'{MODE}_live_{i}.json').exists():raise RuntimeError('Missing layer checks')
        if i>=10:
            for _,depth,j in (x for x in proto.selection(plan) if x[0]==i):
                prompt,case=proto.needle(tok,plan,i,depth,j)
                output=call([prompt],n,base)
                tokens=output['output_ids'][0]
                end=next((k for k,v in enumerate(tokens) if v in eos),len(tokens))
                text=tok.decode(tokens[:end],skip_special_tokens=False)
                answers.append(dict(**case,output=output,stop_index=end,eos=eos,text=text,**proto.score(text,case['gold'])))
                if len(answers)%5==0 or plan['quick']:
                    write(MODE+'_needles.json',answers)
                    print(f'{MODE} retrieval {len(answers)}/{len(proto.selection(plan))}',flush=True)
            write(MODE+'_needles.json',answers)
            continue
        if rnd>4:
            for m in ([2,3] if FUSED else [1]):
                call(ids,8,m)
                call(ids,6,m,3 if rnd==5 else 4)
            continue
        # A warmup also primes all worker events. No sample enters the denominator twice.
        warm=call(ids,8,base,1)
        samples={}
        for name in (['plain','forward'] if (rnd+i)%2 else ['forward','plain']):
            samples[name]=call(ids,n,base,int(name=='forward'))
            print(MODE,i,name,'%.3f s'%samples[name]['wall_s'],flush=True)
        anchor=samples['plain']['output_ids']
        if samples['forward']['output_ids']!=anchor:raise RuntimeError('Instrumentation changed generated tokens')
        if warm['output_ids']!=[x[:8] for x in anchor]:raise RuntimeError('Warmup prefix drift')
        first=call(ids,1,base)
        if first['output_ids']!=[x[:1] for x in anchor]:raise RuntimeError('One-token prefix drift')
        row=dict(index=i,length=l,batch=b,n=n,ns=ns,prompt_hashes=[proto.digest(x) for x in ids],
                 first=first,**samples,detail=[])
        rows.append(row)
        write(MODE+'_rows.json',rows)
        # A different generation call for streaming. No use of callback counts as model step counts.
        row['stream']=call(ids,8,base,stream=True)
        for m in (([2,3] if (rnd+i)%2 else [3,2]) if FUSED else [1]):
            if m==2:call(ids,8,m)
            v=call(ids,8,m,2)
            if m==base and v['output_ids']!=warm['output_ids']:raise RuntimeError('Layer probe changed token IDs')
            row['detail'].append(v)
        write(MODE+'_rows.json',rows)
        print(f"{MODE} {l}x{b} | decode interval {row['forward']['stats']['tpot_ms']:.4f} ms",flush=True)
    ctl.close()

def stream_first(engine,ids,n):
    import time
    inp=[x[:] for x in ids]
    if len(inp)==1:inp=inp[0]
    stamp=None;first_len=None;frames=0
    start=time.perf_counter()
    try:
        stream=engine.generate(input_ids=inp,sampling_params=dict(temperature=0.,max_new_tokens=n,ignore_eos=True),stream=True)
        for packet in stream:
            arrival=time.perf_counter()
            frames+=1
            items=packet if isinstance(packet,list) else [packet]
            for obj in items:
                if not isinstance(obj,dict):continue
                vals=obj.get('output_ids')
                if not vals:continue
                if stamp is None:stamp=(arrival-start)*1000;first_len=len(vals)
        return dict(first_packet_ms=stamp,first_packet_tokens=first_len,frames=frames,
                    ttft_ms=stamp if first_len==1 and frames>1 else None)
    except Exception as e:
        return dict(ttft_ms=None,error=str(e)[:240])

def read_file(name):return json.loads((ROOT/name).read_text())

def main():
    import sglang as sgl
    from sglang.srt.server_args import ServerArgs
    plan=read_file('plan.json')
    opts=dict(plan['config'],max_total_tokens=CAPACITY)
    opts['model_path']=os.environ['EXP28_MODEL']
    if 'stream_interval' in inspect.signature(ServerArgs).parameters:opts['stream_interval']=1
    write(MODE+'_config.json',{k:v for k,v in opts.items() if k not in ('host','log_level','model_path')})
    opts.setdefault('log_level','warning')
    print('Starting offline engine',MODE,flush=True)
    engine=sgl.Engine(**opts)
    try:benchmark(engine,plan)
    finally:engine.shutdown()
if MODE.startswith('native'):
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    native_observer(MHATokenToKVPool)
if FUSED:
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    attach(MHATokenToKVPool,torch)
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    attach_decode(TritonAttnBackend,torch)
if FUSED or MODE.startswith('native'):
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    watch28.install(ModelRunner,torch,TritonAttnBackend,MHATokenToKVPool,control,write,MODE)
if __name__=='__main__':main()
