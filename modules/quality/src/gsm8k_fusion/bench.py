"""Dedicated offline worker. Import in __mp_main__ also installs the adapter in spawned workers."""
import exp19_policy as policy
import mmap,struct,os,json, sys, inspect, hashlib
from pathlib import Path
MODE=os.environ.get('EXP19_MODE','test')
ROOT=Path(os.environ.get('EXP19_OUT','.'))

def write(name,obj):
    p=ROOT/name
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    t.replace(p)

def load_steps(torch,device):
    record=torch.load(os.environ['EXP19_SCALE'],map_location='cpu',weights_only=True)['layers']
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
    if getattr(original,'_exp19_marker',False):return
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
        ks,vs=pool._exp19_scales[i]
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
    decode._exp19_marker=True
    backend.forward_decode=decode

def attach(cls,torch):
    if getattr(cls,'_exp19_attached',False):return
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
        self._exp19_scales=[(steps['k'][i].contiguous(),steps['v'][i].contiguous()) for i in range(28)]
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
        ks,vs=self._exp19_scales[i]
        kv_ops.store(cache_k,cache_v,ks,vs,loc,self.k_buffer[i],self.v_buffer[i])
        if self._decoding:self._wrote=True
    def get(self,i,j):
        if not hasattr(self,'_exp19_scales'):return (key if j==0 else value)(self,i)
        i=int(i)
        if self._decoding:
            if not self._wrote:raise RuntimeError('KV read before write')
            if self._pair is None:
                self._pair=kv_ops.read_pair(self.k_buffer[i],self.v_buffer[i],*self._exp19_scales[i],self._pos,False,self._scratch)
            self._readmask|=1<<j
            return self._pair[j]
        return kv_ops.read((self.k_buffer if j==0 else self.v_buffer)[i],self._exp19_scales[i][j])
    cls.__init__=init
    cls.set_kv_buffer=store
    cls.get_key_buffer=lambda self,layer_id:get(self,layer_id,0)
    cls.get_value_buffer=lambda self,layer_id:get(self,layer_id,1)
    cls.get_kv_buffer=lambda self,layer_id:(get(self,layer_id,0),get(self,layer_id,1))
    cls._exp19_attached=True

def benchmark(engine,plan,tokenizer,rows,eos):
    import task19
    ctl=control()
    names=plan['names'];cap=plan['new_tokens']
    calls=[]
    def generate(batch,mode,audit=False):
        ticket=len(calls)+1
        inputs=[r['input_ids'][:] for r in batch]
        params=dict(temperature=0.,max_new_tokens=3 if audit else cap,ignore_eos=audit)
        if not audit:params['stop_token_ids']=sorted(eos)
        struct.pack_into('<IIII',ctl,0,ticket,mode,int(audit),0)
        out=engine.generate(input_ids=inputs,sampling_params=params)
        if not isinstance(out,list) or len(out)!=4:raise RuntimeError('Expected 4 replies')
        ack,seen,steps,slots=struct.unpack_from('<IIII',ctl,64)
        if (ack,seen)!=(ticket,mode):raise RuntimeError('Missing attention acknowledgement')
        seqs=[];lens=[len(r['input_ids']) for r in batch]
        for j,(r,item) in enumerate(zip(batch,out)):
            if item.get('meta_info',{}).get('prompt_tokens') not in (None,lens[j]):raise RuntimeError('Prompt length mismatch')
            if audit:
                ids=list(item['output_ids'])
                if len(ids)!=3:raise RuntimeError('Warmup count')
            else:
                ids,stop,fin=task19.normalize(item,eos,cap)
                text=tokenizer.decode(ids,skip_special_tokens=True)
                r['results'][names[mode]]=dict(task19.scored(text,r['gold'],ids,stop),finish=fin)
            seqs.append(ids)
        exp=task19.expected(lens,seqs)
        calls.append(dict(ticket=ticket,mode=mode,ids=[r['id'] for r in batch],steps=steps,slots=slots,
                      expected=list(exp),audit=audit))
        write('calls.json',calls)
        if exp!=(steps,slots):raise RuntimeError(f'Schedule mismatch: {exp} vs {(steps,slots)}')
        if not (ROOT/'live_0.json').is_file():raise RuntimeError('Missing real layer checks')
    print('Checking all layers on first decode step',flush=True)
    generate(rows[:4],0,True)
    start=time.monotonic()
    for i in range(0,len(rows),4):
        batch=rows[i:i+4]
        for m in task19.schedule(i//4):
            generate(batch,m)
            write('rows.json',rows)
            done=4*(len(calls)-1);total=3*len(rows)
            eta=(time.monotonic()-start)*(total-done)/done/60
            correct=sum(r['results'][names[m]]['correct'] for r in batch)
            print(f'{done}/{total} outputs | batch {1+i//4} | {names[m]} | correct {correct}/4 | ETA {eta:.1f} min',flush=True)
    ctl.close()

def prepare(plan,path):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    cfg=json.loads((Path(path)/'generation_config.json').read_text())
    stop=cfg['eos_token_id']
    eos=set(stop if isinstance(stop,list) else [stop])|{tok.eos_token_id}
    if not all(isinstance(v,int) and v>=0 for v in eos):raise ValueError('Missing EOS')
    rows=read_file('selection.json')
    for r in rows:
        r['input_ids']=list(tok.apply_chat_template([dict(role='user',content=r['question']+'\n\n'+plan['instruction'])],
                         tokenize=True,add_generation_prompt=True))
        r['results']={}
        if not 0<len(r['input_ids'])<plan['config']['context_length']-plan['new_tokens']:raise ValueError('Input outside context budget')
    write('sampling.json',dict(eos=sorted(eos),temperature=0,cap=plan['new_tokens'],batch_size=4,forced=False))
    return tok,rows,eos

def read_file(name):return json.loads((ROOT/name).read_text())

def main():
    import sglang as sgl
    from sglang.srt.server_args import ServerArgs
    plan=read_file('plan.json')
    prepared=prepare(plan,os.environ['EXP19_MODEL'])
    opts=plan['config']
    opts['model_path']=os.environ['EXP19_MODEL']
    if 'stream_interval' in inspect.signature(ServerArgs).parameters:opts['stream_interval']=1
    write(MODE+'_config.json',{k:v for k,v in opts.items() if k not in ('host','log_level','model_path')})
    opts.setdefault('log_level','warning')
    print('Starting offline engine',MODE,flush=True)
    engine=sgl.Engine(**opts)
    try:benchmark(engine,plan,*prepared)
    finally:engine.shutdown()
if MODE=='cross':
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    attach(MHATokenToKVPool,torch)
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    attach_decode(TritonAttnBackend,torch)
if __name__=='__main__':main()
