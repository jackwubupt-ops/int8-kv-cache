"""Dedicated offline worker. Import in __mp_main__ also installs the adapter in spawned workers."""
import exp18_policy as policy
import mmap,struct,os,json, sys, inspect, hashlib
from pathlib import Path
MODE=os.environ.get('EXP18_MODE','test')
ROOT=Path(os.environ.get('EXP18_OUT','.'))

def write(name,obj):
    p=ROOT/name
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    t.replace(p)

def load_steps(torch,device):
    record=torch.load(os.environ['EXP18_SCALE'],map_location='cpu',weights_only=True)['layers']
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
if MODE=='cross':import kv_ops,fusion
_pool=None
def control():
    with (ROOT/'control.bin').open('r+b') as h:return mmap.mmap(h.fileno(),4096)

def attach_decode(backend,torch):
    original=backend.forward_decode
    if getattr(original,'_exp18_marker',False):return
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
                pool._steps=pool._total=0
                pool._checks=[]
            if mode not in (0,1,2) or mode!=pool._mode:raise RuntimeError('Mode changed within a request')
            stream=torch.cuda.current_stream().cuda_stream
            if pool._stream is None:pool._stream=stream
            if stream!=pool._stream:raise RuntimeError('Decode stream changed')
            if not (1<=b<=4 and isinstance(n,int) and 0<n<=min(8193,pos.numel())):raise RuntimeError('Batch shape not supported')
            if pos.ndim!=1 or ptr.ndim!=1 or not pos.is_contiguous() or not ptr.is_contiguous() or not (pos.is_cuda and ptr.is_cuda):raise RuntimeError('Unexpected metadata layout')
            if ptr.dtype not in (torch.int32,torch.int64) or pos.dtype not in (torch.int32,torch.int64):raise RuntimeError('Unexpected metadata dtype')
            pool._steps+=1;pool._total+=n
        if not save_kv_cache or sinks is not None or k is None or v is None:raise RuntimeError('Unsupported attention options')
        if q.numel()!=b*28*128 or q.dtype!=torch.bfloat16 or loc.numel()!=b:raise RuntimeError('Expected Qwen BF16 GQA')
        if pos.numel()!=n:pos=pos[:n]
        ks,vs=pool._exp18_scales[i]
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
                    if int(ptr[0])!=0 or int(ptr[b])!=n or int(lens.min())<=0 or int(lens.max())>2048:
                        raise RuntimeError('Unexpected attention lengths')
                    if pos.min().item()<0 or pos.max().item()>=8193 or pos.unique().numel()!=n:
                        raise RuntimeError('Invalid or shared slot index')
                    if not torch.equal(pos.index_select(0,pointer[1:]-1).long(),loc.reshape(-1).long()):raise RuntimeError('Latest slot mismatch')
                if abs(float(layer.scaling)-128**(-.5))>1e-6 or float(getattr(layer,'logit_cap',0) or 0)>0:
                    raise RuntimeError('Unexpected attention scale or cap')
                if out.shape[0]!=b or out.numel()!=b*28*128 or out.dtype!=q.dtype:raise RuntimeError('Unexpected SGLang output shape')
                pool._shape=tuple(out.shape[1:])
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
                chk=dict(layer=i,batch=b,slots=n,identical=torch.equal(a,f),fused_oracle=fusion.error(f,ref),
                         staged_oracle=fusion.error(a,ref),direct=fusion.compare(a,f,ref,pool._limits),
                         repeat_staged=torch.equal(a,a2),repeat_fused=torch.equal(f,f2),
                         sglang_oracle=fusion.error(out,ref),fused_sglang=fusion.error(f,out))
                pool._checks.append(chk)
                reasons=policy.assess(chk,pool._limits)
                if reasons:
                    chk['reasons']=reasons
                    write('rejected.json',pool._checks)
                    raise RuntimeError(f'Layer {i} failed numerical guard: '+str(reasons))
                if i==27:write('live_'+str(pool._profile)+'.json',pool._checks)
        else:
            if pool._shape is None:raise RuntimeError('Missing reference validation')
            pool.set_kv_buffer(layer,loc,k,v)
            if mode==1:
                kd,vd=kv_ops.read_pair(ki,vi,ks,vs,pos,False,pool._scratch)
            else:
                kd,vd=ki,vi
            out=fusion.decode(q.reshape(b,28,128),kd,vd,ks,vs,pos,ptr,pool._work,mode==2).view(b,*pool._shape)
        if i==27:struct.pack_into('<IIII',pool._ctl,64,pool._ticket,mode,pool._steps,pool._total)
        return out
    decode._exp18_marker=True
    backend.forward_decode=decode

def attach(cls,torch):
    if getattr(cls,'_exp18_attached',False):return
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
        if len(raw)!=56 or any(t.dtype!=torch.int8 or tuple(t.shape)!=(8193,4,128) or not t.is_contiguous() for t in raw):
            raise RuntimeError('Unexpected pool layout')
        if _pool is not None:raise RuntimeError('Single pool required')
        device=raw[0].device
        steps=load_steps(torch,device)
        self._exp18_scales=[(steps['k'][i].contiguous(),steps['v'][i].contiguous()) for i in range(28)]
        self._ctl=control();self._stream=None;self._ticket=-1;self._shape=None
        self._next_layer=0;self._decoding=False;self._limits=read_file('plan.json')
        self._scratch=tuple(torch.empty_like(raw[0],dtype=torch.bfloat16) for _ in range(2))
        self._work=fusion.workspace(device)
        _pool=self
        write('pool.json',dict(pid=os.getpid(),slots=8193,layers=28,dtype='torch.int8',
            kv_bytes=sum(t.numel()*t.element_size() for t in raw),work_bytes=self._work.numel()*4,
            scratch_bytes=sum(t.numel()*t.element_size() for t in self._scratch)))
    def store(self,layer,loc,cache_k,cache_v,k_scale=None,v_scale=None,layer_id_override=None):
        i=int(layer.layer_id if layer_id_override is None else layer_id_override)
        ks,vs=self._exp18_scales[i]
        kv_ops.store(cache_k,cache_v,ks,vs,loc,self.k_buffer[i],self.v_buffer[i])
        if self._decoding:self._wrote=True
    def get(self,i,j):
        if not hasattr(self,'_exp18_scales'):return (key if j==0 else value)(self,i)
        i=int(i)
        if self._decoding:
            if not self._wrote:raise RuntimeError('KV read before write')
            if self._pair is None:
                self._pair=kv_ops.read_pair(self.k_buffer[i],self.v_buffer[i],*self._exp18_scales[i],self._pos,False,self._scratch)
            self._readmask|=1<<j
            return self._pair[j]
        return kv_ops.read((self.k_buffer if j==0 else self.v_buffer)[i],self._exp18_scales[i][j])
    cls.__init__=init
    cls.set_kv_buffer=store
    cls.get_key_buffer=lambda self,layer_id:get(self,layer_id,0)
    cls.get_value_buffer=lambda self,layer_id:get(self,layer_id,1)
    cls.get_kv_buffer=lambda self,layer_id:(get(self,layer_id,0),get(self,layer_id,1))
    cls._exp18_attached=True

def full(engine,requests,n):
    params={'temperature':0.,'max_new_tokens':n,'ignore_eos':True}
    inp=requests[0] if len(requests)==1 else requests
    out=engine.generate(input_ids=inp,sampling_params=params)
    if isinstance(out,dict):out=[out]
    generated=[list(r['output_ids']) for r in out]
    if len(generated)!=len(requests) or not all(len(x)==n for x in generated):raise ValueError('unexpected token count')
    return dict(output_ids=generated)

def make_ids(seed,length):
    # Preserve initial chat markers and the answer cue while varying the body length.
    if not seed or length<32:raise ValueError('bad source prompt')
    mid=seed[12:-12]
    if not mid:raise ValueError('prompt too short')
    return seed[:12]+(mid*(1+length//len(mid)))[:length-24]+seed[-12:]

def measure(raw,refs,anchor):
    import numpy as np
    if raw.ndim!=2 or raw.shape[0]!=len(anchor) or raw.shape[1]<2 or not np.isfinite(raw).all():
        raise ValueError('Expected finite next-token logits, one row per request')
    def logprob(x):
        z=x.astype(np.float64)
        z-=z.max(axis=1,keepdims=True)
        return z-np.log(np.exp(z).sum(axis=1,keepdims=True))
    idx=np.arange(len(raw))
    first=raw.argmax(axis=1)
    tmp=raw.copy()
    tmp[idx,first]=-np.inf
    second=tmp.argmax(axis=1)
    pred=[dict(top1=int(a),top2=int(b),margin=float(row[a])-float(row[b]),anchor=int(c),
               anchor_gap=float(row[a])-float(row[c]),versus={}) for row,a,b,c in zip(raw,first,second,anchor)]
    if refs:lp=logprob(raw)
    for name,ref in refs.items():
        if ref.shape!=raw.shape:raise ValueError('Logit shape changed during replay')
        lr=logprob(ref)
        kl=(np.exp(lr)*(lr-lp)).sum(axis=1)
        mx=np.abs(raw-ref).max(axis=1)
        if not np.isfinite(kl).all() or kl.min() < -1e-10:raise ValueError('Unexpected KL value')
        for j,old in enumerate(ref.argmax(axis=1)):
            pred[j]['versus'][name]=dict(kl=max(0.,float(kl[j])),max_abs=float(mx[j]),
                ref_top1=int(old),ref_gap=float(raw[j,first[j]])-float(raw[j,old]),
                candidate_gap_in_ref=float(ref[j,old])-float(ref[j,first[j]]))
    return pred

def record(pool,cmd,inputs,raw):
    ticket,mode,audit,i=cmd
    plan=pool._limits
    length,b=plan['profiles'][i]
    n=plan['new_tokens']
    arm=(ticket-1)%4
    if ticket!=4*i+arm+1 or mode!=plan['sequence'][arm] or audit!=int(arm==0):raise RuntimeError('Unexpected trace order')
    anchors=plan['anchors'][i][0]
    if ticket!=getattr(pool,'_trace_ticket',0):
        if ticket!=getattr(pool,'_trace_ticket',0)+1 or len(getattr(pool,'_trace_rows',[0]*n))!=n:
            raise RuntimeError('Trace ticket skipped or incomplete')
        pool._trace_ticket=ticket
        pool._trace_rows=[]
        if arm==0:pool._history={'pair_buf':[],'staged':[]}
    k=len(pool._trace_rows)
    if k>=n:raise RuntimeError('Extra sampling step')
    if k==0:
        expected=[u for seed in plan['seeds'][:b] for u in make_ids(seed,length)]
    else:
        expected=[seq[k-1] for seq in anchors]
        if pool._ticket!=ticket or pool._steps!=k:raise RuntimeError('Attention and logits out of sync')
    if inputs!=expected:
        write('input_mismatch.json',dict(ticket=ticket,step=k+1,expected=expected,received=inputs))
        raise RuntimeError('Unexpected history, prefill split or request order')
    target=[seq[k] for seq in anchors]
    refs={key:pool._history[key][k] for key in ([],['pair_buf'],['pair_buf'],['pair_buf','staged'])[arm]}
    pred=measure(raw,refs,target)
    if arm in (0,2):pool._history[plan['names'][mode]].append(raw)
    pool._trace_rows.append(pred)
    if k+1==n:
        write(f'trace_{ticket}.json',dict(ticket=ticket,profile=i,mode=mode,arm=arm,vocab=raw.shape[-1],
              history_checked=True,steps=pool._trace_rows))
        if arm==3:pool._history.clear()
    return target

def attach_logits(cls,torch):
    import functools
    original=cls.forward
    if getattr(original,'_exp18_trace',False):return
    @functools.wraps(original)
    def traced(self,input_ids,*args,**kwargs):
        result=original(self,input_ids,*args,**kwargs)
        pool=_pool
        if pool is None:return result
        cmd=struct.unpack_from('<IIII',pool._ctl,0)
        if not cmd[0]:return result
        x=result.next_token_logits
        if x is None or x.ndim!=2 or not x.is_floating_point():raise RuntimeError('Missing next-token logits')
        # Copy before editing logits. Only the unmodified distribution is analyzed.
        raw=x.detach().float().cpu().numpy().copy()
        ids=input_ids.detach().reshape(-1).cpu().tolist()
        target=record(pool,cmd,ids,raw)
        with torch.no_grad():
            forced=torch.tensor(target,dtype=torch.long,device=x.device).reshape(-1,1)
            x.fill_(-10000.)
            x.scatter_(1,forced,0.)
        return result
    traced._exp18_trace=True
    cls.forward=traced

def benchmark(engine,plan):
    n=plan['new_tokens']
    ctl=control()
    rows=[]
    for i,(length,bs) in enumerate(plan['profiles']):
        ids=[make_ids(x,length) for x in plan['seeds'][:bs]]
        anchors=plan['anchors'][i][0]
        calls=[]
        rows.append(dict(length=length,batch=bs,calls=calls))
        for arm,m in enumerate(plan['sequence']):
            ticket=4*i+arm+1
            struct.pack_into('<IIII',ctl,0,ticket,m,int(arm==0),i)
            print(f'Replay {ticket}/{4*len(plan["profiles"])} | {length} x {bs} | {plan["arms"][arm]}',flush=True)
            result=full(engine,ids,n)
            ack,seen,steps,slots=struct.unpack_from('<IIII',ctl,64)
            if (ack,seen,steps,slots)!=(ticket,m,n-1,bs*sum(range(length+1,length+n))):
                raise RuntimeError(f'Unexpected decoder schedule {(ticket,ack,seen,steps,slots)}')
            if result['output_ids']!=anchors:raise RuntimeError('Returned token history changed')
            if not (ROOT/f'live_{i}.json').exists() or not (ROOT/f'trace_{ticket}.json').exists():
                raise RuntimeError('Missing logits or layer validation')
            calls.append(dict(ticket=ticket,mode=m,steps=steps,slots=slots,forced_ids=result['output_ids']))
            write('rows.json',rows)
    struct.pack_into('<IIII',ctl,0,0,0,0,0)
    ctl.close()

def read_file(name):return json.loads((ROOT/name).read_text())

def main():
    import sglang as sgl
    from sglang.srt.server_args import ServerArgs
    plan=read_file('plan.json')
    opts=plan['config']
    opts['model_path']=os.environ['EXP18_MODEL']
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
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    attach_decode(TritonAttnBackend,torch)
    from sglang.srt.layers.logits_processor import LogitsProcessor
    attach_logits(LogitsProcessor,torch)
if __name__=='__main__':main()
