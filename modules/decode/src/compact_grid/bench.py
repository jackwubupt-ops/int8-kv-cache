"""Dedicated offline worker. Import in __mp_main__ also installs the adapter in spawned workers."""
import exp27_policy as policy
import dispatch
import mmap,struct,os,json, sys, inspect, hashlib
from pathlib import Path
MODE=os.environ.get('EXP27_MODE','test')
ROOT=Path(os.environ.get('EXP27_OUT','.'))

def write(name,obj):
    p=ROOT/name
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    t.replace(p)

def load_steps(torch,device):
    record=torch.load(os.environ['EXP27_SCALE'],map_location='cpu',weights_only=True)['layers']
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
    with (ROOT/'control.bin').open('r+b') as h:return mmap.mmap(h.fileno(),4096)

def attach_decode(backend,torch):
    original=backend.forward_decode
    if getattr(original,'_exp27_marker',False):return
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
                pool._ns=dispatch.partitions(pool._length,pool._batch,pool._limits['new_tokens'],CAPACITY)
                if audit:
                    pool._work=pool._arena[:4*28*pool._ns*132].view(4,28,pool._ns,132)
                elif pool._fast_profile!=profile or pool._work.shape[2]!=pool._ns:
                    raise RuntimeError('Missing audit for this profile')
                pool._steps=pool._total=pool._width_sum=0
                pool._checks=[]
            if mode not in (0,3,4) or mode!=pool._mode:raise RuntimeError('Mode changed within a request')
            stream=torch.cuda.current_stream().cuda_stream
            if pool._stream is None:pool._stream=stream
            if stream!=pool._stream:raise RuntimeError('Decode stream changed')
            if not (1<=b<=4 and isinstance(n,int) and 0<n<=min((CAPACITY+1),pos.numel())):raise RuntimeError('Batch shape not supported')
            if pos.ndim!=1 or ptr.ndim!=1 or not pos.is_contiguous() or not ptr.is_contiguous() or not (pos.is_cuda and ptr.is_cuda):raise RuntimeError('Unexpected metadata layout')
            if ptr.dtype not in (torch.int32,torch.int64) or pos.dtype not in (torch.int32,torch.int64):raise RuntimeError('Unexpected metadata dtype')
            pool._steps+=1;pool._total+=n
            if b!=pool._batch:raise RuntimeError('Batch changed within request')
            pool._grid=dispatch.verify_step(pool._length,b,pool._steps,n,pool._ns,CAPACITY)
            if mode==4:pool._grid=dispatch.compact(pool._length,pool._steps,pool._ns)
            pool._width_sum+=pool._grid
            if mode in (3,4) or audit:
                if mode in (3,4) and (pool._fast.batch!=b or pool._fast_profile!=profile):
                    raise RuntimeError('Stale dispatch context')
        if not save_kv_cache or sinks is not None or k is None or v is None:raise RuntimeError('Unsupported attention options')
        if q.numel()!=b*28*128 or q.dtype!=torch.bfloat16 or loc.numel()!=b:raise RuntimeError('Expected Qwen BF16 GQA')
        if pos.numel()!=n:pos=pos[:n]
        ks,vs=pool._exp27_scales[i]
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
                narrow=dispatch.compact(pool._length,pool._steps,pool._ns)
                # Poison scratch before the new grid so stale partial results cannot mask missed work.
                pool._work.fill_(float('nan'))
                new=pool._fast.run(i,qq,ki,vi,ks,vs,pos,ptr,narrow)
                compact_exact=torch.equal(new.reshape_as(f),f)
                if not compact_exact:
                    write('compact_rejected.json',dict(profile=pool._profile,layer=i,grid=narrow))
                    raise RuntimeError('Compact decode differs from cached baseline')
                chk=dict(compact_grid=narrow,compact_exact=compact_exact,parts=pool._ns,grid=pool._grid,cached_exact=exact,slab_bytes=pool._fast.nbytes,layer=i,batch=b,slots=n,identical=torch.equal(a,f),fused_oracle=fusion.error(f,ref),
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
            out=pool._fast.run(i,q,ki,vi,ks,vs,pos,ptr,pool._grid)
        if i==27:struct.pack_into('<IIIII',pool._ctl,64,pool._ticket,mode,pool._steps,pool._total,pool._width_sum)
        return out
    decode._exp27_marker=True
    backend.forward_decode=decode

def attach(cls,torch):
    if getattr(cls,'_exp27_attached',False):return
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
        self._exp27_scales=[(steps['k'][i].contiguous(),steps['v'][i].contiguous()) for i in range(28)]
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
        ks,vs=self._exp27_scales[i]
        kv_ops.store(cache_k,cache_v,ks,vs,loc,self.k_buffer[i],self.v_buffer[i])
        if self._decoding:self._wrote=True
    def get(self,i,j):
        if not hasattr(self,'_exp27_scales'):return (key if j==0 else value)(self,i)
        i=int(i)
        if self._decoding:
            if not self._wrote:raise RuntimeError('KV read before write')
            if self._pair is None:
                self._pair=kv_ops.read_pair(self.k_buffer[i],self.v_buffer[i],*self._exp27_scales[i],self._pos,False,self._scratch)
            self._readmask|=1<<j
            return self._pair[j]
        return kv_ops.read((self.k_buffer if j==0 else self.v_buffer)[i],self._exp27_scales[i][j])
    cls.__init__=init
    cls.set_kv_buffer=store
    cls.get_key_buffer=lambda self,layer_id:get(self,layer_id,0)
    cls.get_value_buffer=lambda self,layer_id:get(self,layer_id,1)
    cls.get_kv_buffer=lambda self,layer_id:(get(self,layer_id,0),get(self,layer_id,1))
    cls._exp27_attached=True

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
    if getattr(init,'_exp27_observed',False):return
    import functools
    @functools.wraps(init)
    def setup(self,*args,**kwargs):
        init(self,*args,**kwargs)
        arrays=[*self.k_buffer,*self.v_buffer]
        if len(arrays)!=56 or any(t.dtype!=torch.bfloat16 or tuple(t.shape)!=((CAPACITY+1),4,128) for t in arrays):
            raise RuntimeError('Unexpected native KV layout')
        write(MODE+'_pool.json',dict(pid=os.getpid(),dtype='torch.bfloat16',slots=(CAPACITY+1),layers=28,
            kv_bytes=sum(t.numel()*t.element_size() for t in arrays),work_bytes=0,scratch_bytes=0,scale_bytes=0))
    setup._exp27_observed=True
    cls.__init__=setup

def benchmark(engine,plan):
    n=plan['new_tokens']
    ctl=control()
    rows=[]
    ticket=0
    round_no=int(MODE[-1])
    order=dispatch.indices(MODE,plan['quick'])
    for index in order:
        length,bs=plan['profiles'][index]
        offset=plan['offsets'][index]
        ids=[make_ids(x,length) for x in plan['seeds'][offset:offset+bs]]
        if len(ids)!=bs or any(len(seq)!=length for seq in ids):raise RuntimeError('Bad input shape')
        def call(mode):
            nonlocal ticket
            ticket+=1
            size=n if mode else 3
            if FUSED:struct.pack_into('<IIII',ctl,0,ticket,mode,int(mode==0),index)
            result=full(engine,[x[:] for x in ids],size)
            if not FUSED:
                result.update(mode=mode,ticket=ticket)
                return result
            width=plan['grids'][index]['compact' if mode==4 else 'original']
            ack=struct.unpack_from('<IIIII',ctl,64)
            if ack!=(ticket,mode,size-1,bs*sum(range(length+1,length+size)),width*(size-1)):
                raise RuntimeError(f'Unexpected schedule {ack}')
            result.update(ack=list(ack),mode=mode)
            return result
        print(f'EXP27 {MODE} {len(rows)+1}/{len(order)} | input {length}, B={bs} | validating',flush=True)
        guard=call(0)
        if FUSED and not (ROOT/f'{MODE}_live_{index}.json').exists():raise RuntimeError('No layer checks')
        warm=call(3 if FUSED else 1)
        anchor=warm['output_ids']
        def verified(m):
            result=call(m)
            if result['output_ids']!=anchor:
                write('mismatch.json',dict(engine=MODE,profile=index,ticket=ticket,mode=m,expected=anchor,observed=result['output_ids']))
                raise RuntimeError('Token mismatch against current baseline. No speed conclusion.')
            return result
        row=dict(index=index,length=length,batch=bs,offset=offset,
            prompt_hashes=[hashlib.sha256(json.dumps(x).encode()).hexdigest() for x in ids],
            probe=guard,warm=[warm,verified(4 if FUSED else 1)],trials=[])
        rows.append(row)
        for block in range(plan['blocks']):
            for m in (dispatch.call_order(index,block,round_no) if FUSED else (1,)):
                row['trials'].append(verified(m))
            write(MODE+'_rows.json',rows)
            print(f'{length} x {bs} | block {block+1}/{plan["blocks"]} tokens verified',flush=True)
    if ctl is not None:ctl.close()

def read_file(name):return json.loads((ROOT/name).read_text())

def main():
    import sglang as sgl
    from sglang.srt.server_args import ServerArgs
    plan=read_file('plan.json')
    opts=dict(plan['config'],max_total_tokens=CAPACITY)
    opts['model_path']=os.environ['EXP27_MODEL']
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
if __name__=='__main__':main()
