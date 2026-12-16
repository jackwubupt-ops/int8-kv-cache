"""EXP09 supplemental replay and EXP10 static per-channel operator checks."""
import argparse, datetime, fcntl, hashlib, json, math, os, random, re, sys, time
import subprocess, traceback, zipfile, urllib.request
from pathlib import Path
from decimal import Decimal
from itertools import combinations

L = 28
POLICIES = {'BF16':[], 'TH_A':[], 'CH_A':list(range(L)), 'MIX_A':[0,27]}
CAP=2048
INSTRUCTION = r"Please reason step by step. End with the final answer in \boxed{number}. Put only one plain number inside the box, without units."
CAL_HASH = "9c14a4cd4517f752110f5c893aba2bc162d5b212c4eebb50e43647c8ac9b68c3"
def sha(b):
    return hashlib.sha256(b).hexdigest()
def load(p):
    return json.loads(p.read_text(encoding='utf-8'))
def write(p,obj):
    tmp=p.with_name(p.name+'.part')
    tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)
def boxed(text):
    matches=list(re.finditer(r'\\boxed\s*\{',text))
    if not matches:return None
    start=matches[-1].end()
    depth=1
    for i in range(start,len(text)):
        depth+=(text[i]=='{')-(text[i]=='}')
        if depth==0:
            s=text[start:i].strip().replace('−','-')
            s=re.sub(r'\\(?:text|mathrm)\{[A-Za-z $%/²³.\\]*\}\s*$','',s)
            s=s.replace(r'\,','').replace(r'\!','').strip()
            m=re.fullmatch(r'(?:\\?\$\s*)?([+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+))\s*(?:\\?%)?',s)
            if not m:return None
            return m[1].replace(',','')
    return None

def scored(text,gold,tokens,stop):
    pred=boxed(text)
    return dict(text=text,token_ids=tokens,tokens=len(tokens),hit_cap=not stop,
                numeric_box=pred,correct=bool(stop and pred is not None and Decimal(pred)==Decimal(gold)))

def summary(rows):
    n=len(rows)
    info={'n':n,'scores':{},'paired':{}}
    lines=[f'EXP09 GSM8K | n={n} | max_new_tokens={CAP} | EOS and final numeric box required',
           'config   correct    accuracy   cap  no_numeric_box']
    for k in POLICIES:
        vals=[r['results'][k] for r in rows]
        right=sum(x['correct'] for x in vals)
        cap=[r['id'] for r in rows if r['results'][k]['hit_cap']]
        miss=[r['id'] for r in rows if r['results'][k]['numeric_box'] is None]
        info['scores'][k]=dict(correct=right,accuracy=right/n,cap=cap,no_numeric_box=miss,
            wrong=[r['id'] for r in rows if not r['results'][k]['correct']])
        lines.append(f'{k:8} {right:3}/{n:<4}   {right/n:8.3%}   {len(cap):3}  {len(miss):3}')
    lines.append('Paired comparisons: right minus left in pp | left only / right only | exact two-sided McNemar p')
    for k,j in combinations(POLICIES,2):
        def wins(a,b):
            return [r['id'] for r in rows if r['results'][a]['correct'] and not r['results'][b]['correct']]
        left,right=wins(k,j),wins(j,k)
        u,v=len(left),len(right)
        prob=min(1.,2*sum(math.comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
        diff=100*(v-u)/n
        info['paired'][k+' vs '+j]=dict(left_only=left,right_only=right,delta_pp=diff,exact_p=prob)
        lines.append(f'{k} vs {j}: {diff:+.3f} pp | {u}/{v} | p={prob:.6g}')
    lines.append('Primary: CH_A vs MIX_A. Other pairs exploratory. No equivalence, speed or memory claim.')
    return '\n'.join(lines)+'\n',info

def quant(x,step):
    import torch
    f=x.float()
    if step is None:step=f.abs().amax(dim=-1,keepdim=True).clamp_min(1.e-12)/127
    return (torch.round(f/step).clamp(-127,127).to(torch.int8).float()*step).to(x.dtype)

def cache_type(base,steps):
    class Probe(base):
        def __init__(self,policy):
            super().__init__()
            self.policy=policy
            self.calls=[0]*L
            self.static=[0]*L
        def update(self,key_states,value_states,layer_idx,cache_kwargs=None,**kwargs):
            i=layer_idx
            self.calls[i]+=1
            if self.policy!='BF16':
                ch=i in POLICIES[self.policy]
                self.static[i]+=int(ch)
                key_states=quant(key_states,steps['k'][i] if ch else None)
                value_states=quant(value_states,steps['v'][i] if ch else None)
            return super().update(key_states,value_states,i,cache_kwargs,**kwargs)
        def check(self,n):
            if self.calls!=[n]*L or self.static!=[n if i in POLICIES[self.policy] else 0 for i in range(L)]:
                raise RuntimeError('Unexpected cache update count or routing')
    return Probe

def scales(path,torch):
    # Layout and units verified by the uploaded EXP08 protocol.
    layers=torch.load(path,map_location='cpu',weights_only=True)['layers']
    steps={}
    for kv in 'kv':
        blocks=[]
        for i in range(L):
            rec=layers[str(i)] if isinstance(layers,dict) and str(i) in layers else layers[i]
            x=rec[kv+'_absmax'].float().squeeze()
            if tuple(x.shape)==(128,4):x=x.T
            if tuple(x.shape)!=(4,128) or not torch.isfinite(x).all() or (x<=0).any():
                raise ValueError(f'Invalid {kv} absmax at layer {i}')
            blocks.append(x)
        steps[kv]=(torch.stack(blocks).to('cuda')/127)[:,None,:,None,:]
    return steps

def decoder(model,tok,Probe,torch):
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    @torch.inference_mode()
    def generate(batch,policy):
        seqs=[tok.apply_chat_template([{'role':'user','content':r['question']+'\n\n'+INSTRUCTION}],
             tokenize=True,add_generation_prompt=True) for r in batch]
        width=max(map(len,seqs))
        ids=torch.tensor([[pad]*(width-len(s))+s for s in seqs],device='cuda',dtype=torch.long)
        mask=torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in seqs],device='cuda',dtype=torch.long)
        pos=(mask.cumsum(-1)-1).clamp_min(0)
        cache=Probe(policy)
        gen=[[] for _ in batch]
        done=[False]*len(batch)
        for step in range(CAP):
            logits=model(input_ids=ids,attention_mask=mask,position_ids=pos,past_key_values=cache,
                         use_cache=True,logits_to_keep=1,return_dict=True).logits[:,-1,:]
            val,idx=logits.max(-1)
            if not torch.isfinite(val).all():raise ValueError('Nonfinite logits')
            next_ids=idx.tolist()
            for b,t in enumerate(next_ids):
                if not done[b]:
                    gen[b].append(t)
                    done[b]=t in eos
                else:next_ids[b]=pad
            if all(done):break
            ids=ids.new_tensor(next_ids)[:,None]
            pos=pos[:,-1:]+1
            mask=torch.cat((mask,mask.new_ones((len(batch),1))),dim=-1)
        cache.check(step+1)
        return [scored(tok.decode(g,skip_special_tokens=True),r['gold'],g,end) for r,g,end in zip(batch,gen,done)]
    return generate


ROWS_HASH='791077e4cfd5de004769cc9ff6452e6ecb000c7fd6f6b358289d91cacebe50ad'
def inputs(src):
    base=src/'exp09_main_n128_b4'
    if (base/'rows.json').is_file():
        data=(base/'rows.json').read_bytes()
        meta=load(base/'protocol.json')
    else:
        p=next((p for p in (base/'exp09_results.zip',Path('EXP09_results.zip'),Path('exp09_results.zip')) if p.is_file()),None)
        if p is None:raise FileNotFoundError('Keep the original EXP09 folder or place EXP09_results.zip in the working directory.')
        with zipfile.ZipFile(p) as z:
            data=z.read('rows.json')
            meta=json.loads(z.read('protocol.json'))
    if sha(data)!=ROWS_HASH or meta['instruction']!=INSTRUCTION or meta['calibration_sha256']!=CAL_HASH:
        raise ValueError('EXP09 inputs differ from audited run')
    if sha((src/'scales_64.pt').read_bytes())!=CAL_HASH:raise ValueError('EXP05 scales SHA mismatch')
    return json.loads(data),meta

def replay(rows,gen,out):
    import copy
    updates=[];new=copy.deepcopy(rows)
    for i,r in enumerate(rows):
        for k,old in r['results'].items():
            if not old['hit_cap']:continue
            start=i//4*4
            batch=rows[start:start+4]
            print('Replay',r['id'],k,'batch',start//4+1,flush=True)
            answers=gen(batch,k)
            if len(answers)!=4:raise ValueError('Invalid replay size')
            ok=True
            for j,rr in enumerate(batch):
                before=rr['results'][k]['token_ids']
                if answers[j]['token_ids'][:len(before)]!=before:ok=False
            ans=answers[i-start]
            state='prefix_mismatch' if not ok else ('still_capped' if ans['hit_cap'] else 'verified')
            if state=='verified':new[i]['results'][k]=ans
            updates.append(dict(id=r['id'],policy=k,state=state,original_batch=[v['id'] for v in batch],output=ans))
            print('  ',state,ans['tokens'],'tokens | predicted',ans['numeric_box'],'gold',r['gold'])
            write(out/'replay.json',updates)
    if len(updates)!=4:raise ValueError('Expected exactly 4 capped outputs')
    txt,info=summary(new)
    note='EXP09 sensitivity only: replace only exact-prefix, completed replays. Other scores unchanged.\n'
    if any(x['state']!='verified' for x in updates):
        note+='INCOMPLETE: one or more prefixes changed or hit the new cap. Keep original EXP09 as primary.\n'
    write(out/'sensitivity.json',info)
    write(out/'sensitivity.txt',note+txt)
    print(note+txt)

def normalize(x,step,torch):
    return torch.round(x/step).clamp(-127,127).to(torch.int8)
def dynamic(x,torch):
    step=x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127.
    return normalize(x,step,torch),step
def intmm(a,b,torch):
    # Both dimensions are padded or aligned. Never substitute a float product.
    if a.dtype!=torch.int8 or b.dtype!=torch.int8 or not a.is_cuda or not b.is_cuda:
        raise RuntimeError('CUDA INT8 operands required')
    c=torch._int_mm(a.contiguous(),b.t().contiguous().t())
    if c.dtype!=torch.int32 or not c.is_cuda:raise RuntimeError('Expected CUDA INT32 output')
    return c

def probe_layer(q,k,v,sk,sv,torch):
    # q: [28,16,128], k,v: [4,T,128]. Causal queries cover the last 16 positions.
    import torch.nn.functional as F
    n=k.shape[1]
    if q.shape!=(28,16,128) or k.shape!=(4,n,128) or v.shape!=k.shape or n<16 or n>1024:
        raise ValueError('Unexpected Qwen2 GQA shape or sequence length')
    m=((n+15)//16)*16
    q=q.float().reshape(4,112,128)
    k=F.pad(k.float(),(0,0,0,m-n))
    v=F.pad(v.float(),(0,0,0,m-n))
    ki=normalize(k,sk,torch)
    vi=normalize(v,sv,torch)
    # Group each 7 query heads with the matching KV head. Row = head * 16 + time.
    mask=torch.arange(m,device=q.device)[None,:]>(n-16+torch.arange(112,device=q.device).reshape(-1,1)%16)
    def soft(z):return (z/math.sqrt(128)).masked_fill(mask,-float('inf')).softmax(-1)
    ref=soft(q@k.transpose(1,2))@v
    kd=ki.float()*sk
    vd=vi.float()*sv
    a=soft(q@kd.transpose(1,2))@vd
    qi,sq=dynamic(q*sk,torch)
    iqk=torch.stack([intmm(qi[h],ki[h].t(),torch) for h in range(4)])
    p=soft(iqk.float()*sq)
    q_only=p@vd
    pi,sp=dynamic(p,torch)
    ipv=torch.stack([intmm(pi[h],vi[h],torch) for h in range(4)])
    b=ipv.float()*sp*sv
    # TF32 is disabled. The maximum absolute sum of integer products is
    # <=1024*127^2 < 2^24, hence IEEE float32 exactly represents every partial sum.
    err1=(iqk.float()-(qi.float()@ki.float().transpose(1,2))).abs().max()
    err2=(ipv.float()-(pi.float()@vi.float())).abs().max()
    def flat(x):return x.reshape(28,16,128).transpose(0,1).reshape(16,-1)
    def rel(x,y):
        return torch.linalg.vector_norm(flat(x-y),dim=-1)/torch.linalg.vector_norm(flat(y),dim=-1).clamp_min(1.e-12)
    metrics=torch.stack([rel(a,ref),rel(q_only,ref),rel(b,ref),rel(q_only,a),rel(b,q_only)])
    return metrics,torch.stack([err1,err2])

def capture(model,tokens,torch):
    # SDPA interception is scoped to a single eager forward. Observe the inputs
    # after RoPE and return the original SDPA output without modification.
    import torch.nn.functional as F
    original=F.scaled_dot_product_attention
    buf=[]
    def tap(query,key,value,*args,**kw):
        q,k,v=query,key,value
        if q.shape[0]!=1 or q.shape[1]!=28 or k.shape[1] not in (4,28):
            raise RuntimeError('Unexpected SDPA layout')
        if k.shape[1]==28:
            k=k[:,::7];v=v[:,::7]
        buf.append((q[0,:,-16:,:].contiguous(),k[0].contiguous(),v[0].contiguous()))
        return original(query,key,value,*args,**kw)
    F.scaled_dot_product_attention=tap
    try:
        model(input_ids=tokens,use_cache=False,logits_to_keep=1,return_dict=True)
    finally:F.scaled_dot_product_attention=original
    if len(buf)!=28:raise RuntimeError(f'Expected 28 captured SDPA calls, got {len(buf)}. Check transformers and sdpa backend.')
    return buf

NAMES=['A_KV','Q_only','B_QP','Q_vs_A','B_vs_Q']
def operators(rows,model,tok,steps,torch,out):
    import numpy as np
    torch.backends.cuda.matmul.allow_tf32=False
    if not hasattr(torch,'_int_mm'):raise RuntimeError('The original torch 2.8 CUDA environment with torch._int_mm is required')
    if torch.backends.cuda.matmul.allow_tf32:raise RuntimeError('TF32 must be off for exact comparison')
    # Smoke-test aligned integer products before the model probes.
    x=torch.randint(-127,128,(112,128),device='cuda',dtype=torch.int8)
    if not torch.equal(intmm(x,x.t(),torch).float(),x.float()@x.float().t()):
        raise RuntimeError('INT8 product self-test failed')
    logs=[]
    with torch.inference_mode():
        for ix,r in enumerate(rows[::8]):
            prompt=tok.apply_chat_template([{'role':'user','content':r['question']+'\n\n'+INSTRUCTION}],tokenize=True,add_generation_prompt=True)
            seq=prompt+r['results']['BF16']['token_ids'][:64]
            block=capture(model,torch.tensor([seq],device='cuda',dtype=torch.long),torch)
            all_stats=[];checks=[]
            for i,(q,k,v) in enumerate(block):
                stats,errors=probe_layer(q,k,v,steps['k'][i,0],steps['v'][i,0],torch)
                all_stats.append(stats);checks.append(errors)
            errors=torch.stack(checks).amax(0).tolist()
            metrics=torch.stack(all_stats).cpu().numpy()
            if errors!=[0.,0.] or not np.isfinite(metrics).all():
                raise RuntimeError(f'ID {r["id"]} validation failed. QK/PV max errors {errors}')
            logs.append(dict(id=r['id'],length=len(seq),max_integer_error=errors,per_layer=metrics.mean(axis=2).tolist()))
            write(out/'operators.json',logs)
            print(f'EXP10 {ix+1}/16 | id={r["id"]} | QK/PV exact | mean relative L2 %',np.round(metrics.mean(axis=(0,2))*100,4).tolist(),flush=True)
            del block
    arr=np.array([x['per_layer'] for x in logs])
    if arr.shape!=(16,28,5):raise RuntimeError('Incomplete result matrix')
    stats={'metrics':NAMES,'mean':arr.mean(axis=(0,1)).tolist(),'by_layer':arr.mean(axis=0).tolist(),
           'int8_mm_checked_per_product':16*28*4,'max_abs_integer_error':[0,0]}
    write(out/'operator_summary.json',stats)
    txt='EXP10 CH | real CUDA INT8 x INT8 -> INT32 | 16 fixed prefixes x 28 layers x 16 positions\n'
    txt+='QK and PV each checked against 1792 exact reference products. Max absolute integer errors: 0, 0.\n'
    for key,val in zip(NAMES,stats['mean']):txt+=f'{key:12s} relative L2 {val:.5%}\n'
    txt+='A, Q_only, B measured against FP32 attention on captured BF16 inputs. Local operator validation only.\n'
    print(txt);write(out/'operator_summary.txt',txt)

def run(a,src,out,modeldir):
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
    rows,meta=inputs(src)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
    torch.manual_seed(7104)
    tok=AutoTokenizer.from_pretrained(modeldir,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(modeldir,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    cfg=model.config
    if (cfg.model_type,cfg.num_hidden_layers,cfg.num_attention_heads,cfg.num_key_value_heads,cfg.hidden_size)!=('qwen2',28,28,4,3584):
        raise ValueError('Use Qwen2.5-7B-Instruct')
    steps=scales(src/'scales_64.pt',torch)
    write(out/'protocol.json',dict(mode=a.only,torch=torch.__version__,transformers=transformers.__version__,
         gpu=torch.cuda.get_device_name(),script=sha(Path(sys.argv[0]).read_bytes()),model=str(modeldir),
         source_rows=ROWS_HASH,scale_sha256=CAL_HASH,cap=CAP,exp09_batch=4,
         replay='Same full batch; require all old token prefixes; no changes to EXP09.',
         operator='EXP09 rows[::8], prompt plus 64 BF16 tokens; last 16 causal positions. FP32 softmax. Post-RoPE Q and K. Static CH scales. Signed INT8.',
         metrics=NAMES,metrics_axis='per_layer[layer][metric], mean over 16 token positions'))
    if a.only!='operator':
        replay(rows,decoder(model,tok,cache_type(DynamicCache,steps),torch),out)
    if a.only!='replay':operators(rows,model,tok,steps,torch,out)

def main():
    import tempfile
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='exp05_7B_20261213_231302_ob7rlcec')
    p.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    p.add_argument('--only',choices=['both','operator','replay'],default='both')
    p.add_argument('--check',action='store_true')
    p.add_argument('--status',action='store_true')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd();src=Path(a.source).resolve();modeldir=Path(a.model).resolve()
    marker=root/'.exp10-latest'
    if a.status:
        if not marker.is_file():print('No run yet');return
        out=Path(marker.read_text().strip())
        print(out)
        f=out/'status.txt'
        status=f.read_text().strip() if f.exists() else 'STARTING'
        print(status)
        if status=='RUNNING':
            with open(root/'.exp10.lock','a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:print('Worker stopped before completion. See log.')
        if (out/'exp10.log').exists():print('\n'.join((out/'exp10.log').read_text(errors='replace').splitlines()[-18:]))
        return
    os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
    if not a.worker:
        lock=open(root/'.exp10.lock','a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('EXP10 already running. See --status.')
        rows,meta=inputs(src)
        if not (modeldir/'config.json').is_file():p.error('Model directory missing')
        print('EXP09 128 rows and EXP05 scales verified.')
        if a.check:return
        out=Path(tempfile.mkdtemp(prefix='exp10_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'),dir=src))
        write(marker,str(out))
        if not a.foreground:
            log=out/'exp10.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],start_new_session=True,
                  pass_fds=(lock.fileno(),),stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            print('Started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:out=Path(a.worker)
    write(out/'status.txt','RUNNING\n')
    print('Mode',a.only,'Output',out,flush=True)
    try:
        run(a,src,out,modeldir)
        result=out/'exp10_results.zip'
        with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        with zipfile.ZipFile(result) as z:
            if z.testzip() is not None:raise RuntimeError('Bad archive')
    except BaseException:
        write(out/'status.txt','FAILED\n')
        traceback.print_exc();sys.exit(1)
    write(out/'status.txt','SUCCESS\n');print('SUCCESS',result)
if __name__=='__main__':main()
