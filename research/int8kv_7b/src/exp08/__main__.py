"""EXP08, Qwen2.5-7B-Instruct. Local, offline, A-path sensitivity experiment."""
import argparse, datetime, fcntl, hashlib, json, os, random, statistics, subprocess, sys
import tempfile, traceback, zipfile
from pathlib import Path
from collections import defaultdict

L=28
POLICIES={'TH_A':(), 'CH_A':tuple(range(L)), 'MIX_A':(0,27)}
QUESTIONS=[
"A bakery packs 18 trays with 14 rolls each. A cafe buys one third and a school buys 53 more rolls. How many full bags of 7 can be made from the remainder? Explain each step.",
"A cyclist travels 18 km at 12 km/h, rests for 15 minutes and returns at 9 km/h. What is the average speed including the rest? Show your work.",
"A club earns $16 per ticket and pays $90 rent and $3 per visitor. How many tickets are needed for a profit of at least $200? Check both sides of the cutoff.",
"Three pumps fill a tank in 12, 18 and 36 hours respectively. The fastest pump stops after 2 hours. When is the tank full? Explain.",
"A library has 240 books, 35% of them fiction. It receives 30 new fiction books. What fraction is fiction now? Simplify and explain.",
"A shop cuts a price by 20% and then adds 8% tax. The final cost is $86.40. Find the original price and verify the result.",
"A train leaves at 09:42 and covers 150 km at 75 km/h with two 8-minute stops. A bus leaves 7 minutes after arrival. Find the bus time step by step.",
"A jar has 4 red and 6 green marbles. Draw two without replacement. Explain two ways to find the probability they have different colors.",
"Explain how to use a queue to find the shortest path on an unweighted grid. Walk through an example.",
"Write a Python implementation of a stable merge of two sorted iterators. Explain how it handles ties.",
"Describe what a database index on (city, year) does for three different example queries.",
"Give a worked example of a deadlock between two transactions. Explain one prevention strategy.",
"Describe how a rainbow forms, separating the roles of refraction, reflection and dispersion.",
"Explain the distinction between heat and temperature, using two containers of water as an example.",
"Explain how a refrigerator moves energy from its interior to the room. Use four numbered steps.",
"Write a short guide to checking whether a line chart is misleading, with examples of axis and sampling problems."
]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(data if isinstance(data,str) else json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(p)
def load(p):
    return json.loads(p.read_text())
def layout(obj):
    # Collect [layer, KV head, channel] blocks independent of checkpoint field names.
    import numpy as np
    out={}; parts=defaultdict(dict)
    def walk(x,key):
        if isinstance(x,dict):
            for k,v in x.items():walk(v,key+(str(k),))
        elif isinstance(x,(tuple,list)):
            for i,v in enumerate(x):walk(v,key+(str(i),))
        elif hasattr(x,'shape'):
            if hasattr(x,'detach'): x=x.detach().float().cpu().numpy()
            a=np.asarray(x).squeeze()
            if a.ndim<2 or a.shape[-2:] not in [(4,128),(128,4)]:return
            if a.shape[-1]==4:a=a.swapaxes(-2,-1)
            if L in a.shape[:-2]:
                a=np.moveaxis(a,a.shape.index(L),-3)
                for i,t in enumerate(a.reshape(-1,L,4,128)):
                    out['/'.join(key)+f'#{i}']=t
            else:
                for i,t in enumerate(a.reshape(-1,4,128)):
                    for j,field in enumerate(key):
                        if field.isdigit() and int(field)<L:
                            parts['/'.join(key[:j]+('*',)+key[j+1:])+f'#{i}'][int(field)]=t
    walk(obj,())
    for k,rows in parts.items():
        if len(rows)==L:out[k]=np.stack([rows[i] for i in range(L)])
    return out
def identify(obj,cal):
    import numpy as np
    candidates=layout(obj)
    scales={}; audit={}
    for kv in 'kv':
        goal=np.array(cal['channel_spread'][kv]['per_layer_within_head_max'])
        choices=[]
        for name,a in candidates.items():
            if not np.isfinite(a).all() or (a<=0).any():continue
            med=np.partition(a,63,axis=-1)[:,:,63]
            error=min(float(np.max(np.abs((a.max(2)/m).max(1)/goal-1))) for m in [med,np.median(a,axis=2)])
            choices.append((error,name))
        choices.sort()
        if not choices or choices[0][0]>0.012:
            raise ValueError(f'No validated absmax {kv} block. Candidate errors {choices[:8]}. Keys {list(candidates)[:20]}')
        err,name=choices[0]
        for other_err,other in choices[1:]:
            if other_err>err+1e-5:break
            if not np.allclose(candidates[other]/candidates[other].mean(), candidates[name]/candidates[name].mean(),rtol=1e-4):
                raise ValueError(f'Ambiguous {kv} blocks: {name}, {other}')
        scales[kv]=candidates[name].copy()
        audit[kv]=dict(block=name,max_relative_fingerprint_error=err)
    return scales,audit
def units(a,observed):
    # A raw absmax differs from a quantization step by 127x. Reject unclear units.
    import numpy as np
    r=float(np.median(observed/a))
    if 0.015<r<3:return a/127.,r,'absmax/127'
    if 4<r<330:return a,r,'step'
    raise ValueError(f'Cannot validate scale units, median observed/stored={r}')
def quant(x,step):
    import torch
    f=x.float()
    if step is None:step=f.abs().amax(dim=-1,keepdim=True).clamp_min(1.e-12)/127
    return (torch.round(f/step).clamp(-127,127).to(torch.int8).float()*step).to(x.dtype)
def bootstrap(xs):
    rng=random.Random(7104)
    means=sorted(statistics.mean(rng.choices(xs,k=len(xs))) for _ in range(4000))
    return [means[100],means[3899]]
def report(rows):
    lines=[f'EXP08 | {len(rows)} prompts | decode only | equal prompt weights | KL(BF16 || candidate), nats',
           'policy    mean_KL   top1_match   decode_positions']
    data={}
    for name in POLICIES:
        vals=[r[name] for r in rows]
        m=statistics.mean(v['kl'] for v in vals)
        match=statistics.mean(v['top1'] for v in vals)
        count=sum(v['n'] for v in vals)
        lines.append(f'{name:8} {m:9.6f}    {match:8.3%}   {count}')
        data[name]=dict(kl=m,top1=match,positions=count)
    for name in ('TH_A','CH_A'):
        diff=[r['MIX_A']['kl']-r[name]['kl'] for r in rows]
        key='MIX_A minus '+name
        b=bootstrap(diff) if len(rows)>=8 else None
        lines.append(f'{key} KL {statistics.mean(diff):+.6f}, lower on {sum(v<0 for v in diff)}/{len(rows)} prompts'+
                     (f', exploratory paired bootstrap 95% [{b[0]:+.6f}, {b[1]:+.6f}]' if b else ''))
        data[key]=dict(delta=statistics.mean(diff),paired_prompt_bootstrap_95=b)
    lines.append('Negative delta favors MIX_A. Fixed BF16 histories. No task score, hardware speed or memory claim.')
    return '\n'.join(lines)+'\n',data
def locate(root,manual):
    if manual:return Path(manual).resolve()
    dirs=[d for d in root.glob('exp05_7B_*') if (d/'scales_64.pt').is_file() and (d/'calibration.json').is_file()]
    if len(dirs)!=1:raise SystemExit('Specify one EXP05 directory with --source /path/to/exp05_7B_...')
    return dirs[0]
def execute(args,src,out):
    import torch, numpy as np, transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 CUDA required')
    torch.manual_seed(7104)
    cal=load(src/'calibration.json')['64']
    path=src/'scales_64.pt'
    sha=digest(path)
    if cal['samples']!=64 or sha!=cal['sha256']:raise ValueError('EXP05 calibration SHA256 mismatch')
    protocol=src/'exp06'/'protocol.json'
    if protocol.exists() and load(protocol)['checkpoint_sha256']!=sha:raise ValueError('EXP06 calibration mismatch')
    raw,audit=identify(torch.load(path,map_location='cpu',weights_only=True),cal)
    print('Calibration checked',sha,audit)
    model_path=Path(args.model).resolve()
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_path,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    cfg=model.config
    if (cfg.model_type,cfg.num_hidden_layers,cfg.num_key_value_heads,cfg.hidden_size//cfg.num_attention_heads)!=('qwen2',28,4,128):
        raise ValueError('Expected Qwen2.5 7B with 28 layers, 4 KV heads and 128 channels')
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    steps={}; observed={'k':[], 'v':[]}
    class Probe(DynamicCache):
        def __init__(self,name,observe=False):
            super().__init__()
            self.policy=name
            self.observe=observe
            self.calls=[0]*L
            self.static=[0]*L
        def update(self,key_states,value_states,layer_idx,cache_kwargs=None,**kwargs):
            i=layer_idx
            if self.observe and self.calls[i]==0:
                for tag,x in [('k',key_states),('v',value_states)]:
                    observed[tag].append((i,x[0].float().abs().amax(dim=1)))
            self.calls[i]+=1
            if self.policy!='BF16':
                ch=i in POLICIES[self.policy]
                self.static[i]+=int(ch)
                key_states=quant(key_states,steps['k'][i] if ch else None)
                value_states=quant(value_states,steps['v'][i] if ch else None)
            return super().update(key_states,value_states,i,cache_kwargs,**kwargs)
    @torch.inference_mode()
    def run(name,ids,forced=None,observe=False):
        c=Probe(name,observe)
        prefix=ids
        seq=[]; logits=[]
        for j in range(len(forced) if forced is not None else args.tokens+1):
            z=model(input_ids=prefix,past_key_values=c,use_cache=True,logits_to_keep=1,return_dict=True).logits[0,-1].float()
            logits.append(z)
            token=int(z.argmax()) if forced is None else forced[j]
            seq.append(token)
            if token in eos:break
            prefix=ids.new_tensor([[token]])
        if c.calls!=[len(seq)]*L or c.static!=[len(seq) if i in POLICIES.get(name,()) else 0 for i in range(L)]:
            raise RuntimeError('Unexpected routing or cache calls')
        if len(seq)<2:raise RuntimeError('No decode positions')
        scores=torch.stack(logits)
        if not torch.isfinite(scores).all():raise ValueError('Nonfinite logits')
        return seq,scores
    def compare(ref,z):
        import torch.nn.functional as F
        p=F.log_softmax(ref,dim=-1)
        q=F.log_softmax(z,dim=-1)
        kl=(p.exp()*(p-q)).sum(-1)
        if not torch.isfinite(kl).all() or kl.min().item() < -1e-5:raise ValueError('Invalid KL')
        same=ref.argmax(-1)==z.argmax(-1)
        return dict(n=len(kl)-1,kl=kl[1:].mean().item(),top1=same[1:].float().mean().item(),
                    prefill_kl=kl[0].item(),per_position_kl=kl.tolist(),per_position_match=same.tolist())
    meta=dict(model=str(model_path),torch=torch.__version__,transformers=transformers.__version__,
              gpu=torch.cuda.get_device_name(),calibration_sha256=sha,static_layers=POLICIES,calibration=audit,
              source=str(src),decode_limit=args.tokens,script_sha256=digest(Path(sys.argv[0])),
              cache='symmetric signed INT8 roundtrip before DynamicCache storage, BF16 SDPA, prefill and decode',
              metric='Teacher-forced BF16 greedy trajectory. First prefill prediction excluded. EOS prediction included.')
    rows=[]
    for i,prompt in enumerate(QUESTIONS[:args.samples]):
        ids=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,add_generation_prompt=True,return_tensors='pt').to('cuda')
        seq,ref=run('BF16',ids,observe=(i==0))
        if i==0:
            for tag in 'kv':
                obs=torch.stack([t for _,t in sorted(observed[tag])]).cpu().numpy()
                s,ratio,unit=units(raw[tag],obs)
                audit[tag].update(observed_to_stored_median=ratio,units=unit)
                steps[tag]=torch.tensor(s,dtype=torch.float32,device='cuda')[:,None,:,None,:]
            _,control=run('BF16',ids,seq)
            if not torch.equal(ref,control):raise RuntimeError('BF16 replay logits differ')
            del control
            print('BF16 replay exact. Scales:',audit)
            write(out/'protocol.json',meta)
        row=dict(index=i,prompt=prompt,prompt_ids=ids[0].tolist(),bf16_tokens=seq,eos=seq[-1] in eos)
        for name in POLICIES:
            replay,z=run(name,ids,seq)
            if replay!=seq:raise RuntimeError('History mismatch')
            row[name]=compare(ref,z)
            del z
        rows.append(row)
        write(out/'rows.json',rows)
        print(f'{i+1}/{args.samples} decode={len(seq)-1}', '  '.join(f"{k} KL={row[k]['kl']:.6f}" for k in POLICIES))
    summary,data=report(rows)
    print(summary)
    write(out/'summary.txt',summary);write(out/'summary.json',data)
    with zipfile.ZipFile(out/'exp08_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('protocol.json','summary.txt','summary.json','rows.json'):z.write(out/name,name)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',help='EXP05 directory containing scales_64.pt and calibration.json')
    p.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    p.add_argument('--samples',type=int,default=len(QUESTIONS))
    p.add_argument('--tokens',type=int,default=48,help='decode positions per prompt, excluding prefill')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.samples<=len(QUESTIONS) or not 1<=a.tokens<=256:p.error('samples 1..16, tokens 1..256')
    root=Path.cwd()
    src=locate(root,a.source)
    if not (src/'scales_64.pt').is_file() or not (src/'calibration.json').is_file():p.error('Missing calibration files')
    if not (Path(a.model)/'config.json').is_file():p.error('Missing model; specify --model')
    os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
    if not a.worker:
        lock=open(root/'.exp08.lock','a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('EXP08 already running here')
        out=Path(tempfile.mkdtemp(prefix='exp08_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'),dir=src))
        if not a.foreground:
            log=out/'exp08.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],start_new_session=True,pass_fds=(lock.fileno(),),
                                      stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            print('EXP08 started. PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:out=Path(a.worker)
    print('EXP08 |',a.samples,'prompts | decode limit',a.tokens,'|',out,flush=True)
    write(out/'status.txt','RUNNING\n')
    try:execute(a,src,out)
    except BaseException:
        write(out/'status.txt','FAILED\n');traceback.print_exc();sys.exit(1)
    write(out/'status.txt','SUCCESS\n')
    print('SUCCESS',out/'exp08_results.zip')
if __name__=='__main__':main()
