"""HumanEval code quality supplement. Independent from EXP28. Use Python 3.10+ on Linux."""
import argparse, sys, os, platform, hashlib, json, zipfile, subprocess, datetime, time, traceback
import shutil, fcntl, tempfile, csv, importlib.metadata as metadata
from pathlib import Path
from collections import Counter
from kv import CAP,POLICIES,L,scales,cache_type,decoder
import judge

ROOT=Path.cwd()
HOME=ROOT/'humaneval_supplement'
APP=Path(sys.argv[0]).absolute()
CAL='9c14a4cd4517f752110f5c893aba2bc162d5b212c4eebb50e43647c8ac9b68c3'
GEN='HumanEval_generations.zip'
FINAL='HumanEval_results.zip'
INSTRUCTION="""Complete the Python programming task below. Return a single fenced Python code block with the full definition of the requested function, including its original name and parameters. Include required imports and any needed helper functions. Use only the Python standard library. Do not include tests, examples, explanations, input/output code or calls outside function definitions.

```python
"""
def question(p):return INSTRUCTION+p['prompt']+'\n```\nRequested function: '+p['entry_point']
def digest(data):return hashlib.sha256(data).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf8'))
def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(data if isinstance(data,str) else json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)
def now():return datetime.datetime.now().isoformat(timespec='seconds')
def log(*s):print(now(),*s,flush=True)
def require(cond,msg):
    if not cond:raise ValueError(msg)
def pack(out,name,files):
    tmp=out/(name+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(out/f,f)
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'Corrupt result zip')
    tmp.replace(out/name)
def inputs(a):
    src=Path(a.source).resolve()
    mp=Path(a.model).resolve()
    cal=src/'scales_64.pt'
    require(cal.is_file() and digest(cal.read_bytes())==CAL and read(src/'calibration.json')['64']['sha256']==CAL,'EXP05 scales missing or changed: '+str(cal))
    cfg=read(mp/'config.json')
    require((cfg['model_type'],cfg['num_hidden_layers'],cfg['num_key_value_heads'],cfg['hidden_size']//cfg['num_attention_heads'])==('qwen2',28,4,128),'Expected Qwen2.5-7B-Instruct')
    weights=sorted(set(read(mp/'model.safetensors.index.json')['weight_map'].values())) if (mp/'model.safetensors.index.json').exists() else ['model.safetensors']
    for f in weights+['tokenizer_config.json','tokenizer.json','generation_config.json']:
        require((mp/f).is_file() and (mp/f).stat().st_size>0,'Missing '+str(mp/f))
    return dict(model=str(mp),scales=str(cal),calibration_sha256=CAL)
def plan(tasks):
    return dict(name='HumanEval standalone greedy chat Pass@1',dataset_sha256=judge.HASH,
        package_sha256=digest(APP.read_bytes()),seed=7104,batch_size=4,max_new_tokens=CAP,
        protocol='BF16 Transformers SDPA. Quantize-dequantize K and V on prefill and decode before BF16 storage. TH_A dynamic per token per KV head. CH_A static EXP05 per layer/head/channel.',
        policies=list(POLICIES),task_ids=[p['task_id'] for p in tasks],
        prompt_hashes=[digest(question(p).encode()) for p in tasks],instruction=INSTRUCTION,
        primary='CH_A minus BF16. Other pairs exploratory. No speed, equivalence or serving claim.',
        score='One greedy answer per task. First Python/plain fence else whole text. Require def entry_point, keep supplied helpers, original tests. Capped answers eligible. No repair or resampling.')
def verify(proto,outputs,tasks):
    require(all(proto.get(k)==v for k,v in plan(tasks).items()),'Protocol mismatch. Use the original package.')
    require(proto['inputs']['calibration_sha256']==CAL,'Unexpected scale hash')
    require(list(outputs)==proto['task_ids'],'Incomplete or duplicate tasks')
    for results in outputs.values():
        require(list(results)==list(POLICIES),'Missing policy')
        for r in results.values():
            require(type(r['eos'])==bool and type(r['text'])==str and len(r['text'])<=100000 and
                0<len(r['tokens'])<=CAP and (r['eos'] or len(r['tokens'])==CAP) and
                all(type(i)==int and i>=0 for i in r['tokens']) and r['input_tokens']>0,'Invalid prediction')
        require(len({r['input_tokens'] for r in results.values()})==1,'Input length drift')
def generate(a,out,tasks):
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'BF16 CUDA required')
    torch.manual_seed(7104)
    info=inputs(a)
    proto=dict(plan(tasks),inputs={'calibration_sha256':info['calibration_sha256']})
    protocol=out/'protocol.json'
    if protocol.exists():require(read(protocol)==proto,'Resume protocol differs')
    else:write(protocol,proto)
    rowsfile=out/'predictions.json'
    rows=read(rowsfile) if rowsfile.exists() else {p['task_id']:{} for p in tasks}
    require(list(rows)==proto['task_ids'],'Bad checkpoint IDs')
    log('Loading model')
    steps=scales(Path(info['scales']),torch)
    tok=AutoTokenizer.from_pretrained(info['model'],local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(info['model'],dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    decode=decoder(model,tok,cache_type(DynamicCache,steps),torch)
    for offset in range(0,len(tasks),4):
        batch=tasks[offset:offset+4]
        ids=[p['task_id'] for p in batch]
        for mode in POLICIES:
            if all(mode in rows[k] for k in ids):continue
            require(not any(mode in rows[k] for k in ids),'Partial checkpoint')
            answers=decode([dict(question=question(p)) for p in batch],mode)
            for k,item in zip(ids,answers):rows[k][mode]=item
            write(rowsfile,rows)
            log(sum(map(len,rows.values())),'/ 492',mode,'batch',1+offset//4,'/ 41 | caps',sum(not r['eos'] for r in answers))
    verify(proto,rows,tasks)
    pack(out,GEN,['protocol.json','predictions.json'])
    log('Generation complete',out/GEN)
def score(out,tasks):
    with zipfile.ZipFile(out/GEN) as z:
        require(len(z.infolist())==2 and all(f.file_size<40000000 for f in z.infolist()),'Invalid bundle')
        proto,outputs=[json.loads(z.read(k)) for k in ('protocol.json','predictions.json')]
    verify(proto,outputs,tasks)
    write(out/'protocol.json',proto)
    write(out/'predictions.json',outputs)
    write(out/'status.txt','CHECKING_JUDGE')
    judge.health()
    log('Restricted judge preflight OK. Replaying all reference solutions.')
    n=judge.canonical(tasks)
    log('Reference tests',n,'/ 164')
    write(out/'status.txt','SCORING')
    scored={}
    for p in tasks:
        tid=p['task_id']
        scored[tid]={}
        for policy,r in outputs[tid].items():
            code,style=judge.extract(r['text'])
            status=judge.trial(p,code) if code.strip() else 'empty'
            scored[tid][policy]=dict(passed=status=='pass',status=status,style=style,
                capped=not r['eos'],tokens=len(r['tokens']),extracted=code)
        if len(scored)%10==0 or len(scored)==n:log('Scored',len(scored),'/ 164 tasks')
    write(out/'scores.json',scored)
    pairs=judge.paired(scored)
    metrics={}
    report=['HumanEval | full 164 | greedy chat Pass@1 | Transformers BF16 KV roundtrip simulation',
            'Reference replay 164/164 | cap 1024 | capped outputs evaluated as-is',
            'policy   pass       Pass@1   cap  restricted']
    for key in POLICIES:
        rr=[v[key] for v in scored.values()]
        cnt=Counter(r['status'] for r in rr)
        ok=cnt['pass']
        cap=sum(r['capped'] for r in rr)
        metrics[key]=dict(correct=ok,n=n,pass_at_1=ok/n,capped=cap,passed_without_cap=sum(r['passed'] and not r['capped'] for r in rr),counts=dict(cnt))
        report.append(f"{key:7} {ok:3}/{n}  {ok/n:8.3%}  {cap:4}  {cnt['restricted_import_or_access']:5}")
    report.append('Paired differences, exact two-sided McNemar tests. Primary CH_A minus BF16.')
    for label,item in pairs.items():
        report.append(f"{label} {item['delta_pp']:+.3f} pp | lost {len(item['left_only'])} gained {len(item['right_only'])} | p={item['exact_mcnemar_p']:.6g}")
    report.append('Original HumanEval tests with local chat extraction and restricted stdlib. No performance or equivalence claim.')
    write(out/'metrics.json',dict(policies=metrics,pairs=pairs,reference_pass=n,
        judge='seccomp x86_64, 3s CPU, 5s wall, 512MiB AS, fresh process',generations_sha256=digest((out/GEN).read_bytes())))
    with (out/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['task_id','policy','passed','status','capped','tokens','style'])
        for tid,items in scored.items():
            for policy,row in items.items():w.writerow([tid,policy]+[row[k] for k in ['passed','status','capped','tokens','style']])
    write(out/'summary.txt','\n'.join(report)+'\n')
    pack(out,FINAL,['protocol.json','predictions.json','metrics.json','scores.json','scores.csv','summary.txt'])
    print('\n'.join(report),flush=True)
    log('SUCCESS',out/FINAL)
    write(out/'status.txt','SUCCESS')
def worker(a,out,tasks):
    try:
        if not (out/GEN).exists():
            write(out/'status.txt','WAITING_GPU_LOCK')
            log('Waiting for shared EXP12/EXP28 lock before loading CUDA')
            (ROOT/'exp12_sgl').mkdir(exist_ok=True)
            with (ROOT/'exp12_sgl/active.lock').open('a') as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX)
                write(out/'status.txt','GENERATING')
                # The generation interpreter exits before any candidate is tested.
                subprocess.run([sys.executable,'-u',str(APP),'--source',a.source,'--model',a.model,
                        '--generate-worker',str(out)],pass_fds=(gpu.fileno(),a.worker),check=True)
        if a.generate_only:
            write(out/'status.txt','GENERATED')
            log('Generation only. Use --collect then --evaluate',GEN)
            return
        score(out,tasks)
    except BaseException:
        traceback.print_exc()
        state='SCORING_FAILED' if (out/GEN).exists() else 'FAILED'
        write(out/'status.txt',state)
        if state=='SCORING_FAILED':log('No score published. --collect preserves predictions. Retry --evaluate on a compatible isolated Linux host.')
        raise SystemExit(1)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='calibration')
    p.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    g=p.add_mutually_exclusive_group()
    for opt in ['status','collect','check','self-test','resume']:
        g.add_argument('--'+opt,action='store_true')
    g.add_argument('--evaluate',metavar='HumanEval_generations.zip',help='Offline judge only, no model or GPU')
    p.add_argument('--generate-only',action='store_true')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    p.add_argument('--generate-worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.evaluate and a.generate_only:p.error('--evaluate cannot be combined with --generate-only')
    os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    os.umask(0o077)
    tasks=judge.problems()
    if a.generate_worker:
        generate(a,Path(a.generate_worker),tasks)
        return
    if a.self_test:
        judge.health()
        print('Restricted judge health OK. Reference replay',judge.canonical(tasks),'/ 164')
        return
    HOME.mkdir(exist_ok=True)
    latest=HOME/'latest'
    if a.status or a.collect or a.resume or a.worker is not None:
        if not latest.exists():raise SystemExit('No HumanEval run yet')
        out=Path(latest.read_text().strip())
        require(out.parent==HOME and out.is_dir(),'Invalid run pointer')
        state=(out/'status.txt').read_text().strip()
    if a.worker is not None:
        worker(a,out,tasks)
        return
    lock=(HOME/'active.lock').open('a')
    running=False
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:running=True
    if a.status:
        print(out,state,sep='\n')
        if not running and state not in ['GENERATED','SUCCESS','FAILED','SCORING_FAILED']:print('Worker stopped. Use --resume.')
        if (out/'run.log').exists():print('\n'.join((out/'run.log').read_text(errors='replace').splitlines()[-18:]))
        if state=='SUCCESS' and not (out/'run.log').stat().st_size:print((out/'summary.txt').read_text())
        return
    if a.collect:
        if state=='SUCCESS':name=FINAL
        elif (out/GEN).exists():name=GEN
        else:raise SystemExit('No complete archive yet. Use --status.')
        with zipfile.ZipFile(out/name) as z:require(z.testzip() is None,'Zip CRC failure')
        tmp=ROOT/(name+'.part')
        shutil.copyfile(out/name,tmp)
        tmp.replace(ROOT/name)
        print(state,ROOT/name,'sha256',digest((ROOT/name).read_bytes()))
        return
    if a.check:
        info=inputs(a)
        print('HumanEval 164 tasks, 492 outputs | EXP05 scales verified')
        try:judge.health()
        except Exception as exc:
            print('WARNING: scoring unavailable here.',exc,'Use --generate-only, then --evaluate on compatible Linux.')
        else:print('Restricted judge preflight passed. Full reference replay at scoring time.')
        return
    if running:raise SystemExit('HumanEval active. Use --status.')
    if a.resume:
        if state=='SUCCESS':raise SystemExit('Already successful. Use --collect.')
        if not (out/GEN).exists():inputs(a)
    else:
        if not a.evaluate:inputs(a)
        elif not Path(a.evaluate).is_file():raise SystemExit('Missing generations file.')
        out=Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('run_%Y%m%d_%H%M%S_'),dir=HOME))
        if a.evaluate:shutil.copyfile(a.evaluate,out/GEN)
        write(out/'status.txt','STARTING')
        write(latest,str(out))
    write(out/'status.txt','STARTING')
    (out/'run.log').touch()
    if a.foreground:
        a.worker=lock.fileno()
        worker(a,out,tasks)
    else:
        with (out/'run.log').open('a') as logf:
            proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(lock.fileno())],
                pass_fds=(lock.fileno(),),stdin=subprocess.DEVNULL,stdout=logf,stderr=subprocess.STDOUT,start_new_session=True)
        print('HumanEval queued, PID',proc.pid,'\nOutput',out,'\ntail -f',out/'run.log')
if __name__=='__main__':main()
