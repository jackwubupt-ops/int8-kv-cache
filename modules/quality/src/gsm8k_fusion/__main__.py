"""EXP19: paired GSM8K free generation in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import exp19_policy as policy
import task19
MODES=['cross']
def write(p,x):
    t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(x if isinstance(x,str) else json.dumps(x,indent=2,ensure_ascii=False))
    t.replace(p)
def read(p):return json.loads(p.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def run_cmd(cmd,env,timeout):
    proc=subprocess.Popen([str(x) for x in cmd],env=env,start_new_session=True,stdin=subprocess.DEVNULL)
    try:code=proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        import signal
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:proc.wait(20)
        except subprocess.TimeoutExpired:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        raise RuntimeError('Stage timed out')
    if code:raise RuntimeError('Stage returned exit code '+str(code))

def isolate(root,work,cache,src,model,out):
    env=os.environ.copy()
    for key in list(env):
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','EXP16_','PIP_','UV_','CONDA_','SGLANG_','EXP17_','EXP18_','EXP19_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
            env.pop(key,None)
    for key in ('PATH','LD_LIBRARY_PATH','LIBRARY_PATH','CPATH'):
        if key not in env:continue
        env[key]=os.pathsep.join(x for x in env[key].split(os.pathsep) if x and not re.search(r'/cuda(?:-\d[\d.]*)?/(bin|include|lib64|lib)$',x))
    tmp=cache/'tmp'
    tmp.mkdir(exist_ok=True,parents=True)
    env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',
        TMPDIR=str(tmp),UV_CACHE_DIR=str(cache/'uv'),UV_LINK_MODE='copy',UV_HTTP_TIMEOUT='240',UV_HTTP_RETRIES='4',
        UV_CONCURRENT_DOWNLOADS='3',UV_CONCURRENT_INSTALLS='2',PIP_DISABLE_PIP_VERSION_CHECK='1',
        OMP_NUM_THREADS='4',MAX_JOBS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        TRITON_CACHE_DIR=str(work/'triton-cache'),TORCH_EXTENSIONS_DIR=str(work/'torch-extensions'),
        EXP19_MODEL=str(model),EXP19_SCALE=str(src/'scales_64.pt'),EXP19_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    if quick:p['n']=4
    p['quick']=quick
    if not all(p[k]==v for k,v in policy.LIMITS.items()):raise ValueError('Unexpected guard configuration')
    return p
def paths(root,a):
    work=root/'exp12_sgl/runtime';v=Path(os.getenv('INT8KV_VENV',work/'venv')).resolve()
    cuda=work/'cuda-12.8'
    if not (cuda/'bin/nvcc').is_file():
        compiler=shutil.which('nvcc')
        cuda=Path(os.getenv('CUDA_HOME') or (Path(compiler).resolve().parents[1] if compiler else cuda))
    return work,v,cuda,Path(a.source).resolve(),Path(a.model).resolve()
def check(root,a,plan):
    work,v,cuda,src,model=paths(root,a)
    for item in [v/'bin/python',cuda/'bin/nvcc',src/'scales_64.pt',model/'config.json',model/'generation_config.json']:
        if not item.is_file():raise FileNotFoundError(f'Missing {item}. Keep the existing EXP12 environment.')
    if sha(src/'scales_64.pt')!=plan['calibration']:raise ValueError('Original scales_64.pt expected')
    if not list(model.glob('*.safetensors')):raise ValueError('Local model shards missing')
    sel=task19.choose(a.data,plan)
    print(f"GSM8K hash verified. {len(sel)} questions, {3*len(sel)} outputs, EXP06/09 excluded.")
    print('Found EXP12 venv, CUDA 12.8, weights and matching calibration. No downloads.',flush=True)
def summarize(out,plan):
    def require(ok,msg):
        if not ok:raise RuntimeError(msg)
    kernel=read(out/'kernel_test.json'); pair=read(out/'pair_test.json')
    require(len(kernel)==4 and all(k['write_equal'] and k['read_equal'] for k in kernel),'KV checks missing')
    require(len(pair)==4 and all(k['full'] and k['active'] and k['untouched'] for k in pair),'Read checks missing')
    attn=read(out/'attention_checks.json')
    require([t['lengths'] for t in attn]==[[1],[63,64,65,129],[129]*4,[1025],[1087]*4,[4096],[8192]],'Attention cases missing')
    synthetic=policy.report_checks(attn,plan)
    config=read(out/'cross_config.json')
    require(config==dict(plan['config'],stream_interval=1),'Engine configuration changed')
    pool=read(out/'pool.json')
    require(pool['slots']==8193 and pool['layers']==28 and pool['dtype']=='torch.int8' and pool['kv_bytes']==8193*28672,'Pool mismatch')
    rows=read(out/'rows.json')
    selected=read(out/'selection.json')
    sampling=read(out/'sampling.json')
    calls=read(out/'calls.json')
    eos=set(sampling['eos'])
    n=plan['n'];cap=plan['new_tokens'];names=plan['names']
    require(len(rows)==len(selected)==n and len({r['id'] for r in rows})==n and
        not set(plan['excluded']).intersection(r['id'] for r in rows),'Invalid sample')
    require(sampling==dict(eos=sorted(eos),temperature=0,cap=cap,batch_size=4,forced=False) and eos,'Wrong sampling')
    for r,orig in zip(rows,selected):
        require({k:r[k] for k in ('id','question','gold')}==orig and set(r['results'])==set(names),'Missing or altered question')
        for u in r['results'].values():
            ids=u['token_ids']
            require(0<len(ids)<=cap and not eos.intersection(ids[:-1]) and (ids[-1] in eos or len(ids)==cap),'Invalid sequence')
            require(dict(task19.scored(u['text'],r['gold'],ids,ids[-1] in eos),finish=u['finish'])==u,'Scoring mismatch')
    schedule=[(0,0,True)]+[(i,m,False) for i in range(0,n,4) for m in task19.schedule(i//4)]
    require(len(calls)==len(schedule),'Missing calls')
    for t,(i,m,audit) in enumerate(schedule,1):
        batch=rows[i:i+4]
        seqs=[[0]*3]*4 if audit else [r['results'][names[m]]['token_ids'] for r in batch]
        steps,slots=task19.expected([len(r['input_ids']) for r in batch],seqs)
        require(calls[t-1]==dict(ticket=t,mode=m,ids=[r['id'] for r in batch],audit=audit,steps=steps,slots=slots,expected=[steps,slots]),'Changed schedule')
    audit=read(out/'live_0.json')
    require([x['layer'] for x in audit]==list(range(28)) and all(x['batch']==4 and x['slots']==sum(len(r['input_ids'])+1 for r in rows[:4]) for x in audit),'Invalid live checks')
    live=policy.report_checks(audit,plan)
    warnings=[]
    if plan['quick']:warnings.append('Smoke test only')
    if max(x['fused_sglang']['relative_l2'] for x in audit)>plan['review_limit']:warnings.append('SGLang attention review threshold exceeded')
    if synthetic['nonexact'] or live['nonexact']:warnings.append('Attention not bitwise equal within numerical limits')
    scores={};pairs={}
    lines=[f'EXP19 | GSM8K n={n} | CH_A INT8 | free generation | EOS + numeric box','mode          correct  accuracy   cap  missing_box']
    for name in names:
        good=sum(r['results'][name]['correct'] for r in rows)
        caps=[r['id'] for r in rows if r['results'][name]['hit_cap']]
        miss=[r['id'] for r in rows if r['results'][name]['numeric_box'] is None]
        scores[name]=dict(correct=good,accuracy=good/n,cap=caps,no_numeric_box=miss,wrong=[r['id'] for r in rows if not r['results'][name]['correct']])
        lines.append(f'{name:12} {good:3}/{n:<3}  {100*good/n:7.3f}%  {len(caps):3}  {len(miss):3}')
        if caps or miss:warnings.append(f'{name} inspect cap and box IDs')
    lines.append('Candidate minus reference | ref only / candidate only | exact two-sided McNemar')
    for x,y in [(0,2),(1,2),(0,1)]:
        k=names[y]+'_vs_'+names[x]
        d=pairs[k]=task19.paired(rows,names[x],names[y])
        lines.append(f"{k} {d['delta_pp']:+.3f} pp | {len(d['ref_only'])}/{len(d['candidate_only'])} | p={d['p_exact']:.6g} | differing sequences {len(d['different_sequences'])}/{n}")
    lines+=['Primary: fused vs pair_buf. Other comparisons exploratory. No equivalence or speed claim.']+['REVIEW '+v for v in warnings]
    write(out/'summary.json',dict(scores=scores,pairs=pairs,live=live,synthetic=synthetic,warnings=warnings))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'REVIEW' if warnings else 'SUCCESS'
def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp19.tmp'
    dest=out/('exp19_diagnostics.zip' if state=='FAILED' else 'exp19_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp19.log').exists():
            z.writestr('last_log.txt',(out/'exp19.log').read_bytes()[-16000:])
        z.writestr('status.txt',state+'\n')
    with zipfile.ZipFile(tmp) as z:
        if z.testzip()!=None or z.read('status.txt').decode().strip()!=state:raise RuntimeError('Pack verification failed')
    tmp.replace(dest)
    write(out/'status.txt',state+'\n')
    print(state,dest,flush=True)
def execute(root,a,out):
    plan=getplan(a.quick)
    plan['order']=MODES
    work,v,cuda,src,model=paths(root,a)
    py=v/'bin/python'
    write(out/'status.txt','RUNNING\n')
    stage='prepare'
    try:
        write(out/'selection.json',task19.choose(a.data,plan))
        write(out/'plan.json',plan);write(out/'script.txt',sha(Path(sys.argv[0])))
        env=isolate(root,work,Path(os.getenv('INT8KV_CACHE', root/'.cache/int8kv')),src,model,out)
        env.update(VIRTUAL_ENV=str(v),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),CUDACXX=str(cuda/'bin/nvcc'),
            PATH=str(v/'bin')+':'+str(cuda/'bin')+':'+env['PATH'],
            LD_LIBRARY_PATH=str(cuda/'lib64')+':'+str(cuda/'lib')+':'+env.get('LD_LIBRARY_PATH',''))
        with zipfile.ZipFile(sys.argv[0]) as z:
            for f in ('probe.py','bench.py','kv_ops.py','fusion.py','exp19_policy.py','task19.py'):(out/f).write_bytes(z.read(f))
        (out/'control.bin').write_bytes(bytes(4096))
        for mode in ['probe']+plan['order']:
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP19_MODE=mode),10800)
        stage='summary'
        write(out/'stage.txt',stage+'\n')
        state=summarize(out,plan)
        pack(out,state)
    except BaseException as e:
        import traceback
        traceback.print_exc()
        write(out/'error.json',dict(stage=stage,error=str(e)[:800]))
        write(out/'status.txt','FAILED\n')
        pack(out,'FAILED')
        raise SystemExit(1)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='int8-kv-cache/data/gsm8k/test.jsonl')
    p.add_argument('--source',default='calibration')
    p.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    p.add_argument('--quick',action='store_true',help='Short functional test only')
    p.add_argument('--check',action='store_true')
    p.add_argument('--status',action='store_true')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd()
    folder=root/'exp19_sgl'
    latest=folder/'latest'
    if a.status:
        if not latest.exists():print('No EXP19 run yet');return
        out=Path(latest.read_text().strip())
        if out.parent!=folder:raise ValueError('Unexpected path')
        print('Output',out)
        state=(out/'status.txt').read_text().strip() if (out/'status.txt').exists() else 'STARTING'
        print(state)
        if (out/'stage.txt').exists():print('Stage:',(out/'stage.txt').read_text().strip())
        if state in ('RUNNING','STARTING'):
            with open(folder/'active.lock','a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:print('Worker no longer active. Check log.')
        if (out/'exp19.log').exists():print('\n'.join((out/'exp19.log').read_text(errors='replace').splitlines()[-36:]))
        return
    if not a.worker:
        check(root,a,getplan(a.quick))
        if a.check:return
        folder.mkdir(exist_ok=True)
        handles=[]
        for file in [root/'exp12_sgl/active.lock',folder/'active.lock']:
            h=open(file,'a')
            try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise SystemExit('Another benchmark holds the EXP12 runtime lock.')
            handles.append(h)
        out=Path(tempfile.mkdtemp(prefix='run_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'),dir=folder))
        write(latest,str(out))
        if not a.foreground:
            log=out/'exp19.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP19 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
