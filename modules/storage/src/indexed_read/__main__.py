"""EXP15: offline SGLang benchmark in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
MODES=['native','full','pair','active']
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','PIP_','UV_','CONDA_','SGLANG_','EXP15_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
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
        EXP15_MODEL=str(model),EXP15_SCALE=str(src/'scales_64.pt'),EXP15_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    p.update(profiles=[[128,1],[128,4]] if quick else [[128,1],[1024,1],[128,4],[1024,4]],
             reps=2 if quick else 5,new_tokens=16 if quick else 64,quick=quick,
             protocol='Fixed-length synthesized token inputs; one warmup per profile and API. Non-streaming aggregate output throughput. Separate single-request streaming latency. No prefill cache hits or CUDA graph.',
             adapter='CH_A, no per-token CPU hashing in timed calls. EXP14 both = full. Decode pair converts K,V together. Active converts only indexed slots in decode. Prefill unchanged. Timings include engine IPC and Python.')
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
    for item in [v/'bin/python',cuda/'bin/nvcc',src/'scales_64.pt',model/'config.json']:
        if not item.is_file():raise FileNotFoundError(f'Missing {item}. Keep the existing EXP12 environment.')
    if sha(src/'scales_64.pt')!=plan['calibration']:raise ValueError('Original scales_64.pt expected')
    if not list(model.glob('*.safetensors')):raise ValueError('Local model shards missing')
    print('Found EXP12 venv, CUDA 12.8, weights and matching calibration. No downloads.',flush=True)
def summarize(out,plan):
    summary={'pools':{},'measurements':[],'paired':[],'warnings':[]}
    kernel=read(out/'kernel_test.json')
    if len(kernel)!=4 or not all(k['write_equal'] and k['read_equal'] for k in kernel):
        raise RuntimeError('Triton self-test missing')
    tests=read(out/'pair_test.json')
    if [t['count'] for t in tests]!=[1,129,764,4348] or not all(t['active'] and t['full'] and t['untouched'] for t in tests):
        raise RuntimeError('Missing indexed-read validation')
    warn=summary['warnings']
    records={}
    configs=[]
    for mode in MODES:
        configs.append(read(out/(mode+'_config.json')))
        pool=read(out/(mode+'_pool.json'))
        dtype='torch.int8' if mode!='native' else 'torch.bfloat16'
        if pool['slots']!=8193 or pool['step_bytes']!=(0 if mode=='native' else 114688) or pool['dtype']!=dtype or pool['payload']!=pool['slots']*28672*(1 if mode!='native' else 2):
            raise RuntimeError(f'{mode} pool shape or dtype mismatch')
        if mode!='native':
            cov=read(out/(mode+'_coverage.json'))
            if cov['pid']!=pool['pid'] or any(cov[k]!=28 for k in ('write','read_k','read_v')):raise RuntimeError('Layer coverage missing')
        if mode in ('pair','active'):
            live=read(out/(mode+'_live.json'))
            if live['pid']!=pool['pid'] or live['layers']!=28 or not live['matched'] or live['indexed']!=(mode=='active') or not 0<live['slots']<8193:
                raise RuntimeError('Decode verification failed')
        summary['pools'][mode]=pool
        rows=read(out/(mode+'_rows.json'))
        if [[x['length'],x['batch']] for x in rows]!=plan['profiles']:raise ValueError('Missing benchmark profile')
        records[mode]=rows
        for i,r in enumerate(rows):
            ts=r['trials'];n=plan['new_tokens'];bs=r['batch'];length=r['length']
            if len(ts)!=plan['reps'] or any(t['wall_s']<=0 or len(t['output_ids'])!=bs or any(len(ids)!=n for ids in t['output_ids']) for t in ts):
                raise RuntimeError('Incomplete trial')
            if not r['repeatable'] or any(t['output_ids']!=ts[0]['output_ids'] for t in ts):warn.append(f'{mode} {length}/{bs} generated different tokens across repetitions')
            slot=dict(mode=mode,input=length,batch=bs,output_per_request=n,
                      output_tokens_s=bs*n*len(ts)/sum(t['wall_s'] for t in ts),
                      median_batch_ms=statistics.median(t['wall_s'] for t in ts)*1000,
                      memory=r['memory'],ttft_ms=None,tpot_ms=None)
            if r['memory']['samples']==0:warn.append(f'{mode} {length}/{bs} memory sampler unavailable')
            st=[t['stream'] for t in ts if t.get('stream',{}).get('valid')]
            if bs==1:
                if len(st)==len(ts):
                    for key in ('ttft_ms','tpot_ms'):slot[key]=statistics.median(v[key] for v in st)
                else:warn.append(f'{mode} {length}/1 stream timing unavailable or inconsistent')
            summary['measurements'].append(slot)
    if not all(c==configs[0] for c in configs):raise RuntimeError('Engine configs not identical')
    if len({p['slots'] for p in summary['pools'].values()})!=1:raise RuntimeError('Different pool capacities')
    for i,(length,bs) in enumerate(plan['profiles']):
        def tokens(k):
            return [x for t in records[k][i]['trials'] for seq in t['output_ids'] for x in seq]
        a=tokens('full')
        if not plan['quick']:
            reference=records['full'][i]['trials'][0]['output_ids']
            digest=hashlib.sha256(json.dumps(reference,separators=(',',':')).encode()).hexdigest()
            if digest!=plan['exp13_baseline'][i]:warn.append(f'INT8 baseline differs from EXP13 {length}/{bs}')
        rates={x['mode']:x['output_tokens_s'] for x in summary['measurements'] if x['input']==length and x['batch']==bs}
        for mode in ('pair','active'):
            b=tokens(mode)
            same=sum(x==y for x,y in zip(a,b))
            if same!=len(a):warn.append(f'{mode} vs full output mismatch at {length}/{bs}')
            summary['paired'].append(dict(input=length,batch=bs,mode=mode,matching=same,total=len(a),
                 over_native=rates[mode]/rates['native'],over_full=rates[mode]/rates['full'],over_pair=rates[mode]/rates['pair']))
    lines=['EXP15 | '+('quick' if plan['quick'] else 'full')+' | warmed, offline. Triton tests passed.',
        'mode      input B  out_tok/s batch_ms  TTFT_ms TPOT_ms sampled_max_MiB']
    def fmt(x):return '-' if x is None else f'{x:.3f}'
    for x in summary['measurements']:
        lines.append(f'{x["mode"]:9s} {x["input"]:5} {x["batch"]}  {x["output_tokens_s"]:9.2f} {x["median_batch_ms"]:8.2f} {fmt(x["ttft_ms"]):>8} {fmt(x["tpot_ms"]):>7} {fmt(x["memory"]["max_mib"]):>9} {x["memory"]["scope"]}')
    for x in summary['paired']:
        lines.append(f'{x["input"]}/{x["batch"]} {x["mode"]}: {x["matching"]}/{x["total"]} match, vs full {x["over_full"]:.4f}x, vs pair {x["over_pair"]:.4f}x, vs native {x["over_native"]:.4f}x')
    lines+=['WARNING '+w for w in warn]
    lines+=['Main comparison: active / pair for each workload. Ratios are aggregate throughput. Fixed engine order. Check memory scope in summary.json.']
    text='\n'.join(lines)+'\n'
    write(out/'summary.json',summary);write(out/'summary.txt',text)
    print(text,flush=True)
    return 'REVIEW' if warn else 'SUCCESS'
def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp15.tmp'
    dest=out/('exp15_diagnostics.zip' if state=='FAILED' else 'exp15_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp15.log').exists():
            z.writestr('last_log.txt',(out/'exp15.log').read_bytes()[-16000:])
        z.writestr('status.txt',state+'\n')
    with zipfile.ZipFile(tmp) as z:
        if z.testzip()!=None or z.read('status.txt').decode().strip()!=state:raise RuntimeError('Pack verification failed')
    tmp.replace(dest)
    write(out/'status.txt',state+'\n')
    print(state,dest,flush=True)
def execute(root,a,out):
    plan=getplan(a.quick)
    plan['order']=MODES[::-1] if a.reverse else MODES
    work,v,cuda,src,model=paths(root,a)
    py=v/'bin/python'
    write(out/'status.txt','RUNNING\n')
    stage='prepare'
    try:
        write(out/'plan.json',plan);write(out/'script.txt',sha(Path(sys.argv[0])))
        env=isolate(root,work,Path(os.getenv('INT8KV_CACHE', root/'.cache/int8kv')),src,model,out)
        env.update(VIRTUAL_ENV=str(v),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),CUDACXX=str(cuda/'bin/nvcc'),
            PATH=str(v/'bin')+':'+str(cuda/'bin')+':'+env['PATH'],
            LD_LIBRARY_PATH=str(cuda/'lib64')+':'+str(cuda/'lib')+':'+env.get('LD_LIBRARY_PATH',''))
        with zipfile.ZipFile(sys.argv[0]) as z:
            for f in ('probe.py','bench.py','kv_ops.py'):(out/f).write_bytes(z.read(f))
        for mode in ['probe']+plan['order']:
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP15_MODE=mode),2400)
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
    p.add_argument('--source',default='calibration')
    p.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    p.add_argument('--reverse',action='store_true',help='Reverse engine order for a second independent run')
    p.add_argument('--quick',action='store_true',help='Short functional test only')
    p.add_argument('--check',action='store_true')
    p.add_argument('--status',action='store_true')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd()
    folder=root/'exp15_sgl'
    latest=folder/'latest'
    if a.status:
        if not latest.exists():print('No EXP15 run yet');return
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
        if (out/'exp15.log').exists():print('\n'.join((out/'exp15.log').read_text(errors='replace').splitlines()[-36:]))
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
            log=out/'exp15.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP15 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
