"""EXP09 – paired GSM8K greedy decoding. Only needs the environment used for EXP08."""
import argparse, datetime, fcntl, hashlib, json, math, os, random, re, sys, time
import subprocess, traceback, zipfile, urllib.request
from pathlib import Path
from decimal import Decimal
from itertools import combinations

L = 28
POLICIES = {'BF16':[], 'TH_A':[], 'CH_A':list(range(L)), 'MIX_A':[0,27]}
SEED = 7104
CAP = 1024
INSTRUCTION = r"Please reason step by step. End with the final answer in \boxed{number}. Put only one plain number inside the box, without units."
DATA_URL = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
CAL_HASH = "9c14a4cd4517f752110f5c893aba2bc162d5b212c4eebb50e43647c8ac9b68c3"
TEST_HASH = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
def sha(b):
    return hashlib.sha256(b).hexdigest()
def load(p):
    return json.loads(p.read_text(encoding='utf-8'))
def write(p,obj):
    tmp=p.with_name(p.name+'.part')
    tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)
def key(q,g):
    return sha((' '.join(q.split())+'|'+str(Decimal(g).normalize())).encode())
# Question and answer digests, zero-based IDs from EXP06.
OLD = {
    336: "30f2ce18f381735ab4dfc8c3ff9839850d4d0a085cdca2b26f22d213b6445b91",
    439: "dc3c1b7a42509b37fa497cc3e95b4056f2def1e2d61bf278d71002a18f28bedf",
    92: "840713d74572cf173bd199c3665a643c7c6f5847e0b6799bb8862af88b51ca6f",
    829: "54e27c59978e4e64562f4951a091984af46fdea3ed45a1edcee083f535b71b44",
    1160: "efa5a171cccb83bc861e5650916e75d319baaca9c3b8747eff13d5cd743bd1b2",
    524: "644d66dfe298cf0516742c28b3741ce9caa8cd66b0142df2a634c5fddf74c6e7",
    511: "46db76575779e468d98634d70a9f8b41463832bd50a42e27c6e927228fee5bea",
    802: "6fd6439090cfc7ba76be452d2696c57680840dcbfdc78094ba244c7374da4be5",
    1081: "0a8cf890d850aa96b5db767bb709128486cc26d3acf653211a8cefcea0b55f0d",
    387: "331c5fc02cf26e5735ca0cd3bcf35e2511e346a50f230fb72f4af2d1e17dd009",
    1202: "0f6d4d5504d8457056613b76d57a1450cdb9715f4b3031703b0ef391544c5b64",
    897: "2e9cda8f117359e580f469839c8c9c8712e18fdd61943906932c37d0db0da6a6",
    1092: "0f78a202043d14e418f030a49cbe314c50a32f88c39c88268acc579f73a48745",
    721: "de9135d07beb4cee7dc6d6c4b92756499e247794a1af38572fba1ceb81e788a6",
    541: "be594046a89cef35417cace4816dbd085c4cba5a538303dc20ad7720eaa692b0",
    343: "97ff4f931b40d20b58f5bf304dc88cb45895da46d3ea9638b8830ce2a489e242",
    35: "1f49ea3621eda508bc3ee9632af9cdae09ec5c453888af72ea85ac406f5a29ea",
    626: "8156090ca47e523935cd209504cbdb9106ae95f6aa77af864831453d7a4a7b25",
    843: "bdf337c1f1f85cb4548da66ed9adbee065811f03762e17ef72231f0191ff47ca",
    1261: "4f0e6d019a6f13bdb373d597ccce00d15f13b6ff18345e7f1083309efcaa8722",
    518: "6e4c1ef112802202c00f02aefb5f518a5803d806ac28b95b392f9b599de42ea6",
    251: "37c1a506c7c93d5f07bcfb8a92fe29eb58326dbf7934d26e026c2cd97d0d2b62",
    660: "c2303b1a08c8b5cb29b140cf6f80acf390497aa083bb8d70e7ed0dc7e2bd2515",
    924: "de4e77b4b2a1ca8fb4091f81a7a022498a5c06232bf6e01845bd79eb43862b8c",
    931: "556291a0c51477272724a8d399a8b3df8fe6a321cee4ef01a5817a1d49f2de32",
    691: "dff59835c1d8bc1136469cc409c43374c248d40da277286c0668e10eed69246a",
    1128: "bf2cecc5df086ce0805564c9e316daa4c33d9ab7a3b459b986ab49e2052e9ece",
    115: "a8f57ccac73dd5e735195e79e998ec113c98a5876090a76dfdbbb248428b7b98",
    184: "738c82f62c28f467da08587d4659ddf4110d1fe38e0b689e65c4429dcb524988",
    1248: "0a52941a475e1a474075869ed517645220ea26e1189a6cdc84a2dfe61d368664",
    95: "679e6d31f5d6f1591f4a844adbe344ae2fdd25de2c7d2d02d58782b7a3d7a429",
    358: "ddef2cd5181c46d09d933d64eab0d3f778a4e5dc0563c820573a9078f8418eec",
}

def parse_dataset(blob):
    txt=blob.decode('utf-8-sig').strip()
    rows=json.loads(txt) if txt.startswith('[') else [json.loads(line) for line in txt.splitlines() if line.strip()]
    if len(rows)!=1319:
        raise ValueError('Expected the full 1319-row GSM8K test split')
    data=[]
    for idx,row in enumerate(rows):
        q=row['question'].strip()
        gold=str(row.get('answer',row.get('gold',''))).rsplit('####',1)[-1].strip().replace(',','')
        if not q or not Decimal(gold).is_finite():
            raise ValueError('Invalid row %d'%idx)
        data.append(dict(id=idx,question=q,gold=gold))
    for i,h in OLD.items():
        if key(data[i]['question'],data[i]['gold'])!=h:
            raise ValueError('EXP06 anchor mismatch at ID '+str(i))
    return data

def candidates(root):
    # Limit discovery to test-data candidates under the experiment root.
    skip={'venv-int8kv','.git','models','modelscope','node_modules','__pycache__','.cache','site-packages','tmp'}
    for base,dirs,files in os.walk(root):
        base=Path(base)
        dirs[:]=sorted(d for d in dirs if d not in skip and not d.startswith('.') and len(base.relative_to(root).parts)<6)
        for f in sorted(files):
            low=f.lower()
            p=base/f
            if (low.endswith(('.jsonl','.json','.txt')) and ('test' in low or 'gsm8k' in low or 'gsm8k' in str(base).lower())
                and not p.is_symlink() and 100000<p.stat().st_size<8000000):
                yield str(p),p.read_bytes()
    for p in sorted(root.glob('*.zip')):
        if not p.name.lower().startswith(('exp0','int8kv','gsm8k','autodl')) or not zipfile.is_zipfile(p):
            continue
        with zipfile.ZipFile(p) as z:
            for f in z.infolist():
                name=f.filename.lower()
                if name.endswith(('.jsonl','.json','.txt')) and ('test' in name or 'gsm8k' in name or name.endswith('.jsonl')) and 100000<f.file_size<8000000:
                    yield p.name+'!'+f.filename,z.read(f)

def dataset(root,a,out):
    cache=out/'test.jsonl'
    if a.data:
        p=Path(a.data).resolve()
        blob=p.read_bytes()
        return parse_dataset(blob),str(p),sha(blob)
    for name,b in candidates(root):
        try:
            data=parse_dataset(b)
        except Exception:
            continue
        return data,name,sha(b)
    if a.offline:
        raise FileNotFoundError('No local GSM8K test file. Specify --data path/to/test.jsonl')
    print('No matching local data. Fetching only the pinned GSM8K test.jsonl from GitHub.')
    try:
        with urllib.request.urlopen(DATA_URL,timeout=30) as response:
            b=response.read(8000001)
        data=parse_dataset(b)
    except Exception as e:
        raise RuntimeError('Could not load GSM8K. Use --data /path/to/test.jsonl with the official file.') from e
    cache.write_bytes(b)
    return data,str(cache),sha(b)

def sample(data,n):
    used={' '.join(data[i]['question'].split()) for i in OLD}
    pool=[]
    for r in data:
        text=' '.join(r['question'].split())
        if r['id'] not in OLD and text not in used:
            pool.append(r)
            used.add(text)
    return random.Random(SEED).sample(pool,n)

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

def compute(rows,bs,generate,out):
    start=time.monotonic()
    newly=0
    total=len(rows)*len(POLICIES)
    for first in range(0,len(rows),bs):
        batch=rows[first:first+bs]
        for k in POLICIES:
            if all(k in r['results'] for r in batch):continue
            answers=generate(batch,k)
            if len(answers)!=len(batch):raise RuntimeError('Incomplete batch')
            for r,v in zip(batch,answers):r['results'][k]=v
            write(out/'rows.json',rows)
            newly+=len(batch)
            done=sum(len(r['results']) for r in rows)
            eta=(time.monotonic()-start)/newly*(total-done)/60
            print(time.strftime('%H:%M:%S'),f'{done}/{total} outputs | {k} | batch {first//bs+1} | correct {sum(x["correct"] for x in answers)}/{len(batch)} | ETA {eta:.1f} min',flush=True)
    if any(set(r['results'])!=set(POLICIES) for r in rows):raise RuntimeError('Incomplete experiment')
    txt,info=summary(rows)
    write(out/'summary.txt',txt)
    write(out/'summary.json',info)
    print(txt)
    result=out/'exp09_results.zip'
    tmp=result.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['protocol.json','summary.json','summary.txt','rows.json']:z.write(out/name,name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError('Archive CRC error')
    tmp.replace(result)

def run(a,root,src,out):
    data,location,dh=dataset(root,a,out)
    chosen=sample(data,a.samples)
    path=src/'scales_64.pt'
    ch=sha(path.read_bytes())
    if ch!=CAL_HASH or load(src/'calibration.json')['64']['sha256']!=ch:
        raise ValueError('EXP08 calibration hash mismatch. Use the original EXP05 directory.')
    print('GSM8K test:',location,'| EXP06 anchors verified 32/32 | raw SHA match:',dh==TEST_HASH)
    if dh!=TEST_HASH:print('NOTICE: bytes differ from EXP06. Checked 1319 rows and 32 question+answer anchors.')
    print(f'Calibration verified | {len(chosen)} fresh questions | 0 old IDs | {len(chosen)*4} outputs')
    if a.check:return
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA required')
    torch.manual_seed(SEED)
    model_path=Path(a.model).resolve()
    steps=scales(path,torch)
    meta=dict(experiment='EXP09',seed=SEED,n=a.samples,batch_size=a.batch,max_new_tokens=CAP,
        ids=[r['id'] for r in chosen],excluded_ids=list(OLD),test_sha256=dh,exp06_bytes_equal=dh==TEST_HASH,
        calibration_sha256=ch,model=str(model_path),script_sha256=sha(Path(sys.argv[0]).read_bytes()),
        torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
        static_layers=POLICIES,method='BF16 SDPA, simulated INT8 KV roundtrip before BF16 storage, prefill and decode',
        instruction=INSTRUCTION,scoring='EOS and numeric final boxed answer, exact decimal comparison. All failures in denominator.',
        paired_primary='MIX_A minus CH_A',decoding='greedy independent histories, left padding')
    mp=out/'protocol.json'
    if mp.exists() and load(mp)!=meta:raise ValueError('Protocol changed. Use previous arguments or a new --name.')
    write(mp,meta)
    rp=out/'rows.json'
    rows=load(rp) if rp.exists() else [dict(r,results={}) for r in chosen]
    if [{k:r[k] for k in ('id','question','gold')} for r in rows]!=chosen:raise ValueError('Resume dataset mismatch')
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    cfg=model.config
    if (cfg.model_type,cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.hidden_size//cfg.num_attention_heads)!=('qwen2',28,4,128):
        raise ValueError('Expected Qwen2.5-7B-Instruct')
    gen=decoder(model,tok,cache_type(DynamicCache,steps),torch)
    compute(rows,a.batch,gen,out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='exp05_7B_20261213_231302_ob7rlcec')
    p.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    p.add_argument('--data',help='Official GSM8K test.jsonl, if not found automatically')
    p.add_argument('--offline',action='store_true',help='Disable fallback download of test.jsonl')
    p.add_argument('--samples',type=int,default=128,choices=range(1,129),metavar='1..128')
    p.add_argument('--batch',type=int,default=4,choices=[1,2,4,8])
    p.add_argument('--name',default='main')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--check',action='store_true',help='Check dataset, files and sampling without running the model')
    p.add_argument('--status',action='store_true')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd()
    src=Path(a.source).resolve()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,40}',a.name):p.error('Invalid name')
    out=src/f'exp09_{a.name}_n{a.samples}_b{a.batch}'
    log=out/'exp09.log'
    status=out/'status.txt'
    if a.status:
        print(out)
        if not status.exists():print('No status yet.');return
        print(status.read_text().strip())
        if log.exists():print('\n'.join(log.read_text(errors='replace').splitlines()[-18:]))
        if status.read_text().strip()=='RUNNING':
            with open(root/'.exp09.lock','a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:print('EXP09 lock active')
                else:print('No active EXP09 worker. Rerun the original command to resume.')
        return
    for file in (src/'scales_64.pt',src/'calibration.json',Path(a.model)/'config.json'):
        if not file.is_file():p.error('Missing '+str(file))
    os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
    if not a.worker:
        lock=open(root/'.exp09.lock','a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('EXP09 already running. Use --status.')
        out.mkdir(exist_ok=True)
        if a.check:run(a,root,src,out);return
        if status.exists() and status.read_text().strip()=='SUCCESS' and (out/'exp09_results.zip').exists():
            print('Already complete:',out/'exp09_results.zip');return
        if not a.foreground:
            with log.open('a') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker'],start_new_session=True,pass_fds=(lock.fileno(),),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            print('EXP09 started. PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    write(status,'RUNNING\n')
    print(datetime.datetime.now().isoformat(), 'EXP09',out,flush=True)
    try:run(a,root,src,out)
    except BaseException:
        write(status,'FAILED\n');traceback.print_exc();sys.exit(1)
    write(status,'SUCCESS\n')
    print('SUCCESS',out/'exp09_results.zip')
if __name__=='__main__':main()
