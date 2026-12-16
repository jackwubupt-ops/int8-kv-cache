"""EXP16: offline SGLang benchmark in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','PIP_','UV_','CONDA_','SGLANG_','EXP16_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
            env.pop(key,None)
    for key in ('PATH','LD_LIBRARY_PATH','LIBRARY_PATH','CPATH'):
        if key not in env:continue
        env[key]=os.pathsep.join(x for x in env[key].split(os.pathsep) if x and 'venv-int8kv' not in x and not re.search(r'/cuda(?:-\d[\d.]*)?/(bin|include|lib64|lib)$',x))
    tmp=cache/'tmp'
    tmp.mkdir(exist_ok=True,parents=True)
    env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',
        TMPDIR=str(tmp),UV_CACHE_DIR=str(cache/'uv'),UV_LINK_MODE='copy',UV_HTTP_TIMEOUT='240',UV_HTTP_RETRIES='4',
        UV_CONCURRENT_DOWNLOADS='3',UV_CONCURRENT_INSTALLS='2',PIP_DISABLE_PIP_VERSION_CHECK='1',
        OMP_NUM_THREADS='4',MAX_JOBS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        TRITON_CACHE_DIR=str(work/'triton-cache'),TORCH_EXTENSIONS_DIR=str(work/'torch-extensions'),
        EXP16_MODEL=str(model),EXP16_SCALE=str(src/'scales_64.pt'),EXP16_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    profiles=[[128,1],[128,4]] if quick else [[128,1],[1024,1],[128,4],[1024,4]]
    # Balanced Latin square. Reverse row order for the second set of blocks.
    square=[[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
    orders=[]
    for i in range(len(profiles)):
        q=square[i:]+square[:i]
        orders.append(q if quick else q+q[::-1])
    p.update(profiles=profiles,orders=orders,reps=4 if quick else 8,new_tokens=16 if quick else 64,quick=quick,
             names=['pair','active','pair_buf','active_buf'],
             decode_hash='9610de8c9234a8ab1c62afa9daff4c7e0a08dc848bd398e453f2258548eec98d',
             protocol='One engine, warmed nonstreaming calls. Synchronous batch, each arm once per block. Primary contrast active/pair. Reuse contrasts within read strategy.',
             adapter='CH_A fused writes. Common full prefill, paired K/V decode. Odd modes gather active slots, modes 2 and 3 reuse shared full-shaped BF16 scratch.')
    return p
def paths(root,a):
    work=root/'exp12_sgl/runtime';v=work/'venv'
    cuda=work/'cuda-12.8'
    if not (cuda/'bin/nvcc').is_file():cuda=Path('/usr/local/cuda-12.8')
    return work,v,cuda,Path(a.source).resolve(),Path(a.model).resolve()
def check(root,a,plan):
    work,v,cuda,src,model=paths(root,a)
    for item in [v/'bin/python',cuda/'bin/nvcc',src/'scales_64.pt',model/'config.json']:
        if not item.is_file():raise FileNotFoundError(f'Missing {item}. Keep the existing EXP12 environment.')
    if sha(src/'scales_64.pt')!=plan['calibration']:raise ValueError('Original scales_64.pt expected')
    if not list(model.glob('*.safetensors')):raise ValueError('Local model shards missing')
    print('Found EXP12 venv, CUDA 12.8, weights and matching calibration. No downloads.',flush=True)
def summarize(out,plan):
    def require(ok,msg):
        if not ok:raise RuntimeError(msg)
    kernel=read(out/'kernel_test.json')
    require(len(kernel)==4 and all(k['write_equal'] and k['read_equal'] for k in kernel),'Kernel mismatch')
    tests=read(out/'pair_test.json')
    require([t['count'] for t in tests]==[1,129,764,4348] and all(t['active'] and t['full'] and t['untouched'] for t in tests),'Index tests missing')
    micro=read(out/'micro.json')
    require([t['n'] for t in micro]==[129,764,1025,4348] and all(len(t['us'][key])==6 and all(x>0 for x in t['us'][key]) for t in micro for key in ('full','contiguous','scattered')),'Invalid micro timing')
    config=read(out/'cross_config.json')
    require(config==dict(plan['config'],model_path=config['model_path'],stream_interval=1),'Engine configuration changed')
    pool=read(out/'cross_pool.json')
    require(pool['slots']==8193 and pool['step_bytes']==114688 and pool['dtype']=='torch.int8' and pool['payload']==8193*28672,'KV pool mismatch')
    require(read(out/'cross_coverage.json')==dict(pid=pool['pid'],write=28,read_k=28,read_v=28),'Layer coverage missing')
    for m in range(4):
        live=read(out/f'live_{m}.json')
        require(live['mode']==m and live['matched'] and live['layers']==28 and live['pid']==pool['pid'] and 0<live['slots']<8193,'Live check failed')
    rows=read(out/'rows.json')
    require([[r['length'],r['batch']] for r in rows]==plan['profiles'],'Missing profile')
    n=plan['new_tokens']
    names=plan['names']
    warnings=[]
    summaries=[]
    ticket=0
    lines=['EXP16 | '+('quick' if plan['quick'] else 'full')+' | single engine | output tokens/s',
           'input   B      pair    active    pair_buf  active_buf  active/pair   active_buf/pair_buf']
    for i,row in enumerate(rows):
        l,b=plan['profiles'][i]
        trials=row['trials']
        ref=row['warm'][0]['output_ids']
        digest=hashlib.sha256(json.dumps(ref,separators=(',',':')).encode()).hexdigest()
        if not plan['quick'] and digest!=plan['exp13_baseline'][i]:warnings.append(f'{l}/{b} reference differs from archived output')
        schedule=[(j,m) for j,order in enumerate([[0,1,2,3]]+plan['orders'][i]) for m in order]
        require(len(row['warm'])==4 and [(t['block'],t['mode']) for t in row['warm']+trials]==schedule,'Inconsistent order')
        expected=b*(n-1)*(2*l+n)//2
        for t in row['warm']+trials:
            ticket+=1
            ids=t['output_ids']
            require(t['ticket']==ticket and len(ids)==b and all(len(x)==n for x in ids) and math.isfinite(t['wall_s']) and t['wall_s']>0,'Incomplete call')
            if ids!=ref:warnings.append(f"Ticket {ticket}: output differs")
            if t['steps']!=n-1 or t['slots']!=expected:warnings.append(f"Ticket {ticket}: batch scheduling differs from synchronized decode")
        times=[[t['wall_s'] for t in trials if t['mode']==m] for m in range(4)]
        rate=[len(a)*b*n/sum(a) for a in times]
        effects={}
        for num,den in ((1,0),(3,2),(2,0),(3,1),(3,0)):
            ratios=[a/bb for a,bb in zip(times[den],times[num])]
            effects[names[num]+'_over_'+names[den]]=dict(ratio=rate[num]/rate[den],wins=sum(x>1 for x in ratios),blocks=len(ratios),block_ratios=ratios,median_ratio=statistics.median(ratios))
        summaries.append(dict(length=l,batch=b,rates=dict(zip(names,rate)),effects=effects,ref_hash=digest,expected_slots_per_trial=expected))
        lines.append(f'{l:5} {b:3} '+''.join(f'{r:10.2f}' for r in rate)+f'  {rate[1]/rate[0]:11.4f}x {rate[3]/rate[2]:17.4f}x')
        lines.append(f'   reuse ratios: pair {rate[2]/rate[0]:.4f}x, active {rate[3]/rate[1]:.4f}x')
    lines+=['CUDA events, repeated single-layer calls in us: slots, full, contiguous, scattered']
    for r in micro:lines.append(str(r['n'])+'  '+'  '.join(f"{r['median_us'][k]:.3f}" for k in ['full','contiguous','scattered']))
    lines+=['WARNING '+x for x in warnings[:8]]
    if warnings:lines.append(f'{len(warnings)} warnings, check summary.json')
    lines+=['No native comparison, throughput only. Shared scratch allocated in all tests.']
    write(out/'summary.json',dict(profiles=summaries,warnings=warnings))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'REVIEW' if warnings else 'SUCCESS'
def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp16.tmp'
    dest=out/('exp16_diagnostics.zip' if state=='FAILED' else 'exp16_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp16.log').exists():
            z.writestr('last_log.txt',(out/'exp16.log').read_bytes()[-16000:])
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
        write(out/'plan.json',plan);write(out/'script.txt',sha(Path(sys.argv[0])))
        env=isolate(root,work,Path.home()/'.cache/int8kv-exp12',src,model,out)
        env.update(VIRTUAL_ENV=str(v),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),CUDACXX=str(cuda/'bin/nvcc'),
            PATH=str(v/'bin')+':'+str(cuda/'bin')+':'+env['PATH'],
            LD_LIBRARY_PATH=str(cuda/'lib64')+':'+str(cuda/'lib')+':'+env.get('LD_LIBRARY_PATH',''))
        with zipfile.ZipFile(sys.argv[0]) as z:
            for f in ('probe.py','bench.py','kv_ops.py'):(out/f).write_bytes(z.read(f))
        (out/'control.bin').write_bytes(bytes(4096))
        for mode in ['probe']+plan['order']:
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP16_MODE=mode),2400)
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
    p.add_argument('--source',default='exp05_7B_20261213_231302_ob7rlcec')
    p.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    p.add_argument('--quick',action='store_true',help='Short functional test only')
    p.add_argument('--check',action='store_true')
    p.add_argument('--status',action='store_true')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd()
    folder=root/'exp16_sgl'
    latest=folder/'latest'
    if a.status:
        if not latest.exists():print('No EXP16 run yet');return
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
        if (out/'exp16.log').exists():print('\n'.join((out/'exp16.log').read_text(errors='replace').splitlines()[-36:]))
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
            log=out/'exp16.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP16 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
