"""EXP20: native BF16 vs CH_A INT8 fused attention in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import exp20_policy as policy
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','EXP16_','PIP_','UV_','CONDA_','SGLANG_','EXP17_','EXP18_','EXP19_','EXP20_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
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
        EXP20_MODEL=str(model),EXP20_SCALE=str(src/'scales_64.pt'),EXP20_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    if quick:p.update(profiles=[[128,1]],new_tokens=8,reps=1)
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
    profiles=plan['profiles'];n=plan['new_tokens'];reps=plan['reps']
    results={};pools={};warnings=[];by_engine={};live_checks={}
    if plan['quick']:warnings.append('Quick run for diagnostics only')
    for mode in plan['order']:
        fused=mode.startswith('fused')
        config=read(out/(mode+'_config.json'))
        require(config==dict(plan['config'],stream_interval=1),'Engine options changed')
        if results:require(config==read(out/(plan['order'][0]+'_config.json')),'Model changed')
        pool=pools[mode]=read(out/(mode+'_pool.json'))
        require(pool['dtype']==('torch.int8' if fused else 'torch.bfloat16') and pool['slots']==8193 and pool['layers']==28,'Pool layout')
        require(pool['kv_bytes']==8193*28672*(1 if fused else 2),'KV tensor bytes')
        require(pool['scale_bytes']==(28*2*4*128*4 if fused else 0) and pool['scratch_bytes']==(8193*2*4*128*2 if fused else 0)
                and pool['work_bytes']==(4*28*32*132*4 if fused else 0),'Auxiliary allocation changed')
        rows=read(out/(mode+'_rows.json'))
        indices=list(range(len(profiles)))
        if mode.endswith('2'):indices.reverse()
        require([row['index'] for row in rows]==indices,'Incorrect workload order')
        by_engine[mode]={};results[mode]={};ticket=0
        for row in rows:
            i=row['index'];l,b=profiles[i]
            require([row['length'],row['batch']]==[l,b] and len(row['trials'])==reps,'Trial count')
            if fused:
                checks=read(out/f'{mode}_live_{i}.json')
                require([x['layer'] for x in checks]==list(range(28)) and all(x['batch']==b and x['slots']==(l+1)*b for x in checks),'Layer validation changed')
                live_checks[f'{mode}_{i}']=policy.report_checks(checks,plan)
                if max(x['fused_sglang']['relative_l2'] for x in checks)>plan['review_limit']:warnings.append(f'{mode}/{i} attention above review threshold')
            warm=row['warm']['output_ids']
            for j,t in enumerate([row['probe'],row['warm'],*row['trials'],row['memory_call']]):
                ticket+=1
                size=n if j else 3
                require(len(t['output_ids'])==b and all(len(a)==size for a in t['output_ids']),'Incorrect response length')
                require(0<t['wall_s']<math.inf and math.isclose(t['tokens_s'],size*b/t['wall_s']),'Invalid timing')
                if fused:require(t['ack']==[ticket,2 if j else 0,size-1,b*sum(range(l+1,l+size))],'Attention acknowledgement mismatch')
                if j and warm!=t['output_ids']:warnings.append(f'{mode}/{i}: unstable output at ticket {ticket}')
            if not plan['quick'] and i<4:
                digest=hashlib.sha256(json.dumps(warm,separators=(',',':')).encode()).hexdigest()
                if digest!=plan['digests']['fused' if fused else 'native'][i]:warnings.append(f'{mode}/{i} differs from archived output')
            secs=[t['wall_s'] for t in row['trials']]
            mem=row['memory']
            if mem['scope']!='worker NVML MiB' or mem['samples']<2:warnings.append(f'{mode}/{i}: insufficient process memory samples')
            results[mode][i]=dict(rate=b*n*reps/sum(secs),seconds=sum(secs),median_ms=1000*statistics.median(secs),memory=mem)
            by_engine[mode][i]=warm
    if synthetic['nonexact'] or any(a['nonexact'] for a in live_checks.values()):warnings.append('Nonexact attention within diagnostic tolerances')
    lines=['EXP20 | offline fixed length | '+('quick' if plan['quick'] else 'full'),
           'input  B   native    fused   pooled    N->F      F->N    sampled worker MiB saved']
    totals=[]
    for i,(l,b) in enumerate(profiles):
        def get(mode):return results[mode][i]
        for name in ['native','fused']:
            if by_engine[name+'1'][i]!=by_engine[name+'2'][i]:warnings.append(f'{name}/{i}: output changed across restarts')
        rates=[2*b*n*reps/sum(get(a+j)['seconds'] for j in ['1','2']) for a in ['native','fused']]
        ratios=[get('fused'+j)['rate']/get('native'+j)['rate'] for j in ['1','2']]
        if (ratios[0]-1)*(ratios[1]-1)<0:warnings.append(f'{l}x{b}: throughput ranking changed with order')
        saved=[]
        for j in ['1','2']:
            a,c=[get(name+j)['memory'] for name in ['native','fused']]
            ok=all(m['scope']=='worker NVML MiB' and m['samples']>=2 and m['max_mib'] is not None for m in [a,c])
            saved.append(a['max_mib']-c['max_mib'] if ok else None)
        mem=' / '.join('NA' if x is None else f'{x:+.1f}' for x in saved)
        delta=100*(rates[1]/rates[0]-1)
        lines.append(f'{l:5} {b:2} {rates[0]:8.2f} {rates[1]:8.2f} {delta:+7.2f}% {ratios[0]:8.4f}x {ratios[1]:8.4f}x  {mem}')
        totals.append(dict(length=l,batch=b,native_tok_s=rates[0],fused_tok_s=rates[1],delta_pct=delta,
                           ratios_fused_over_native=ratios,sampled_worker_mib_saved=saved))
    lines+=['Both order ratios = fused / native. Pooled rate = total tokens / timed wall seconds.',
            'Memory sampled separately after warmup. KV bytes exclude extra allocations. No task score or serving claim.']
    lines+=['REVIEW '+s for s in warnings[:12]]
    write(out/'summary.json',dict(profiles=totals,engines=results,pools=pools,warnings=warnings,preflight=synthetic,live=live_checks))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'REVIEW' if warnings else 'SUCCESS'
def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp20.tmp'
    dest=out/('exp20_diagnostics.zip' if state=='FAILED' else 'exp20_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp20.log').exists():
            z.writestr('last_log.txt',(out/'exp20.log').read_bytes()[-16000:])
        z.writestr('status.txt',state+'\n')
    with zipfile.ZipFile(tmp) as z:
        if z.testzip()!=None or z.read('status.txt').decode().strip()!=state:raise RuntimeError('Pack verification failed')
    tmp.replace(dest)
    write(out/'status.txt',state+'\n')
    print(state,dest,flush=True)
def execute(root,a,out):
    plan=getplan(a.quick)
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
            for f in ('probe.py','bench.py','kv_ops.py','fusion.py','exp20_policy.py'):(out/f).write_bytes(z.read(f))
        for mode in ['probe']+plan['order']:
            (out/'control.bin').write_bytes(bytes(4096))
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP20_MODE=mode),10800)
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
    p.add_argument('--quick',action='store_true',help='Short functional test only')
    p.add_argument('--check',action='store_true')
    p.add_argument('--status',action='store_true')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd()
    folder=root/'exp20_sgl'
    latest=folder/'latest'
    if a.status:
        if not latest.exists():print('No EXP20 run yet');return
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
        if (out/'exp20.log').exists():print('\n'.join((out/'exp20.log').read_text(errors='replace').splitlines()[-36:]))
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
            log=out/'exp20.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP20 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
