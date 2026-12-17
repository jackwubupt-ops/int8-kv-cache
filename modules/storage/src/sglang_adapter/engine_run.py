"""Dedicated offline worker. Import in __mp_main__ also installs the adapter in spawned workers."""
import os, json, sys, inspect, hashlib
from pathlib import Path
MODE=os.environ.get('EXP12_MODE','test')
ROOT=Path(os.environ.get('EXP12_OUT','.'))

def write(name,obj):
    p=ROOT/name
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
    t.replace(p)

def emit(rec):
    with (ROOT/f'{MODE}.events.trace.jsonl').open('a') as f:
        f.write(json.dumps(rec,separators=(',',':'))+'\n')

def load_steps(torch,device):
    record=torch.load(os.environ['EXP12_SCALE'],map_location='cpu',weights_only=True)['layers']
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

def digest(t):
    import torch
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

def attach(cls,torch):
    if getattr(cls,'_exp12_attached',False):return
    init=cls.__init__
    sig=inspect.signature(init)
    set_sig=inspect.signature(cls.set_kv_buffer)
    if 'dtype' not in sig.parameters or not {'layer','loc','cache_k','cache_v'}<=set(set_sig.parameters):
        raise RuntimeError('Pool API mismatch: '+str(sig)+' '+str(set_sig))
    integer=MODE=='int8'
    dtype=torch.int8 if integer else torch.bfloat16
    original={n:getattr(cls,n) for n in ('get_key_buffer','get_value_buffer','get_kv_buffer')}
    def setup(self,*args,**kwargs):
        bound=sig.bind(self,*args,**kwargs)
        bound.apply_defaults()
        if bound.arguments['dtype']!=torch.bfloat16:raise ValueError('Expected BF16 input dtype')
        bound.arguments['dtype']=dtype
        init(*bound.args,**bound.kwargs)
        raw=list(self.k_buffer)+list(self.v_buffer)
        if len(raw)!=56 or any(t.dtype!=dtype or t.ndim!=3 or tuple(t.shape[1:])!=(4,128) for t in raw):
            raise RuntimeError('Unexpected K/V pool shapes or storage dtype')
        if int(getattr(self,'start_layer',0) or 0)!=0:raise RuntimeError('Only TP=PP=1 is supported')
        self._xsteps=load_steps(torch,raw[0].device)
        self._xlast={}
        import uuid
        self._xid=uuid.uuid4().hex
        self._xseq=[0]*28
        self._xready=True
        emit(dict(kind='pool',pool=self._xid,dtype=str(dtype),layers=28,slots=int(raw[0].shape[0]),
                  payload=sum(t.numel()*t.element_size() for t in raw),
                  step_bytes=sum(t.numel()*t.element_size() for t in self._xsteps.values())))
    def store(self,*args,**kwargs):
        x=set_sig.bind(self,*args,**kwargs)
        x.apply_defaults()
        p=x.arguments
        layer=p.get('layer_id_override')
        i=int(p['layer'].layer_id if layer is None else layer)
        if not 0<=i<28:raise ValueError('layer out of range')
        loc=p['loc'].reshape(-1).long()
        if not len(loc):return
        n=len(loc)
        if p['cache_v'] is None:raise ValueError('Separate K/V tensors required')
        rec=dict(kind='write',pool=self._xid,layer=i,n=n,seq=self._xseq[i])
        self._xseq[i]+=1
        for code,buf in (('k',self.k_buffer),('v',self.v_buffer)):
            src=p['cache_'+code].reshape(n,4,128)
            if src.dtype!=torch.bfloat16:raise ValueError('BF16 Qwen tensors required')
            step=self._xsteps[code][i]
            q=torch.round(src.float()/step).clamp(-127,127).to(torch.int8)
            expected=(q.float()*step).to(torch.bfloat16)
            buf[i].index_copy_(0,loc,q if integer else expected)
            rec[code]=digest(expected)
        self._xlast[i]=(loc.clone(),rec)
        emit(rec)
    def get(self,i,code):
        idx=int(i)
        if not getattr(self,'_xready',False):
            return original['get_key_buffer' if code=='k' else 'get_value_buffer'](self,i)
        buf=(self.k_buffer if code=='k' else self.v_buffer)[idx]
        # Correctness bridge: transient per-layer BF16 buffer consumed by SGLang Triton.
        result=(buf.float()*self._xsteps[code][idx]).to(torch.bfloat16) if integer else buf
        if idx in self._xlast:
            loc,rec=self._xlast[idx]
            if digest(result.index_select(0,loc))!=rec[code]:raise RuntimeError('KV readback mismatch')
            emit(dict(kind='read',pool=self._xid,code=code,layer=idx,n=rec['n'],seq=rec['seq']))
        return result
    def key(self,layer_id):return get(self,layer_id,'k')
    def value(self,layer_id):return get(self,layer_id,'v')
    def pair(self,layer_id):return key(self,layer_id),value(self,layer_id)
    cls.__init__=setup
    cls.set_kv_buffer=store
    cls.get_key_buffer=key
    cls.get_value_buffer=value
    cls.get_kv_buffer=pair
    cls._exp12_attached=True

def main():
    import sglang as sgl
    from transformers import AutoTokenizer
    from sglang.srt.server_args import ServerArgs
    model=os.environ['EXP12_MODEL']
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    cases=json.loads((ROOT/'prompts.json').read_text())
    batches=[tok.apply_chat_template([{'role':'user','content':r['text']}],tokenize=True,add_generation_prompt=True) for r in cases]
    opts=dict(model_path=model,dtype='bfloat16',tp_size=1,attention_backend='triton',
              sampling_backend='pytorch',skip_tokenizer_init=True,disable_cuda_graph=True,
              disable_radix_cache=True,disable_overlap_schedule=True,disable_custom_all_reduce=True,
              mem_fraction_static=0.82,max_total_tokens=2048,context_length=1024,
              max_running_requests=1,chunked_prefill_size=-1,page_size=1,random_seed=7104,
              disable_piecewise_cuda_graph=True,disable_cuda_graph_padding=True,
              log_level='warning')
    params=inspect.signature(ServerArgs).parameters
    optional={'disable_piecewise_cuda_graph','disable_custom_all_reduce','disable_cuda_graph_padding','host','log_level'}
    opts={k:v for k,v in opts.items() if k not in optional or k in params}
    write(MODE+'_config.json',{k:v for k,v in opts.items() if k not in ('host','log_level','model_path')})
    opts.setdefault('log_level','warning')
    print('Starting SGLang offline engine:',MODE,flush=True)
    engine=sgl.Engine(**opts)
    results=[]
    try:
        for j,ids in enumerate(batches):
            if MODE=='native' and j>0:break
            n=8 if MODE=='native' else 16
            res=engine.generate(input_ids=ids,sampling_params={'temperature':0.0,'max_new_tokens':n,'ignore_eos':True})
            if isinstance(res,list):res=res[0]
            out=list(res['output_ids'])
            if len(out)!=n or any(type(t)!=int or t<0 for t in out):raise ValueError('Unexpected output IDs')
            results.append(dict(id=cases[j]['id'],prompt_ids=ids,output_ids=out))
            print(MODE,'question',cases[j]['id'],len(ids),'input tokens,',len(out),'generated',flush=True)
            write(MODE+'_answers.json',results)
    finally:
        engine.shutdown()

if MODE in ('reference','int8'):
    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    attach(MHATokenToKVPool,torch)
if __name__=='__main__':main()
