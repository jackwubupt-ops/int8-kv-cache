"""EXP21: paired CH_A decode dispatch optimization in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import exp21_policy as policy
import dispatch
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','EXP16_','PIP_','UV_','CONDA_','SGLANG_','EXP17_','EXP18_','EXP19_','EXP20_','EXP21_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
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
        EXP21_MODEL=str(model),EXP21_SCALE=str(src/'scales_64.pt'),EXP21_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    if quick:p.update(profiles=[[128,1],[1920,4]],new_tokens=8,blocks=2)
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
    config=read(out/'fused_config.json')
    require(config==dict(plan['config'],stream_interval=1),'Engine configuration changed')
    pool=read(out/'fused_pool.json')
    require(pool['kv_bytes']==8193*28672 and pool['dtype']=='torch.int8' and pool['slots']==8193,'Pool layout')
    rows=read(out/'rows.json')
    require([[r['length'],r['batch']] for r in rows]==plan['profiles'],'Missing profiles')
    lines=['EXP21 | CH_A INT8 fused baseline vs cached dispatch + per-layer outputs',
           'input    B     baseline    cached    delta%   paired wins    baseline-first / cached-first ratios']
    n=plan['new_tokens'];blocks=plan['blocks'];ticket=0
    warnings=[];profiles=[]
    if plan['quick']:warnings.append('Smoke test only')
    for i,row in enumerate(rows):
        l,b=plan['profiles'][i]
        require(i==row['index'],'Wrong profile order')
        checks=read(out/f'fused_live_{i}.json')
        require([x['layer'] for x in checks]==list(range(28)) and all(x['batch']==b and x['slots']==(l+1)*b and
                x['cached_exact'] and x['slab_bytes']==28*b*28*128*2 for x in checks),'Layer validation failed')
        live=policy.report_checks(checks,plan)
        if max(x['fused_sglang']['relative_l2'] for x in checks)>plan['review_limit']:warnings.append(f'{l}/{b} above SGLang review threshold')
        anchor=row['warm'][0]['output_ids']
        digest=hashlib.sha256(json.dumps(anchor,separators=(',',':')).encode()).hexdigest()
        if not plan['quick'] and digest!=plan['digests'][i]:warnings.append(f'{l}/{b} baseline differs from EXP20')
        expected=[0,2,3]+[m for j in range(blocks) for m in dispatch.call_order(i,j)]
        calls=[row['probe']]+row['warm']+row['trials']
        require(len(row['warm'])==2 and [t['mode'] for t in calls]==expected,'Changed call order')
        for t in calls:
            ticket+=1
            m=t['mode'];size=n if m else 3
            require(t['ack']==[ticket,m,size-1,b*sum(range(l+1,l+size))],'Invalid decode signature')
            require(len(t['output_ids'])==b and all(len(v)==size for v in t['output_ids']) and
                    0<t['wall_s']<math.inf and math.isclose(t['tokens_s'],b*size/t['wall_s']),'Invalid timing')
            if m:require(t['output_ids']==anchor,'Output mismatch')
        ts={m:[t['wall_s'] for t in row['trials'] if t['mode']==m] for m in (2,3)}
        rates=[blocks*b*n/sum(ts[m]) for m in (2,3)]
        ratios=[x/y for x,y in zip(ts[2],ts[3])]
        order_ratios=[]
        for first in [2,3]:
            jset=[j for j in range(blocks) if dispatch.call_order(i,j)[0]==first]
            order_ratios.append(sum(ts[2][j] for j in jset)/sum(ts[3][j] for j in jset))
        if (order_ratios[0]-1)*(order_ratios[1]-1)<0:warnings.append(f'{l}/{b} ranking changed with order')
        wins=sum(r>1 for r in ratios);delta=100*(rates[1]/rates[0]-1)
        lines.append(f'{l:5} {b:4} {rates[0]:10.2f} {rates[1]:9.2f} {delta:+8.3f}  {wins}/{blocks}   {order_ratios[0]:.5f} / {order_ratios[1]:.5f}')
        profiles.append(dict(length=l,batch=b,baseline_tok_s=rates[0],cached_tok_s=rates[1],delta_pct=delta,wins=wins,
              block_ratios=ratios,order_ratios=order_ratios,live=live,all_tokens_matched=True,slab_bytes=checks[0]['slab_bytes']))
    lines+=['Same engine. Ratios = cached / baseline. No BF16, task accuracy or peak memory inference.']
    lines+=['REVIEW '+w for w in warnings]
    write(out/'summary.json',dict(profiles=profiles,warnings=warnings,preflight=synthetic))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'REVIEW' if warnings else 'SUCCESS'
def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp21.tmp'
    dest=out/('exp21_diagnostics.zip' if state=='FAILED' else 'exp21_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp21.log').exists():
            z.writestr('last_log.txt',(out/'exp21.log').read_bytes()[-16000:])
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
            for f in ('probe.py','bench.py','kv_ops.py','fusion.py','exp21_policy.py','dispatch.py'):(out/f).write_bytes(z.read(f))
        for mode in ['probe']+plan['order']:
            (out/'control.bin').write_bytes(bytes(4096))
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP21_MODE=mode),10800)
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
    folder=root/'exp21_sgl'
    latest=folder/'latest'
    if a.status:
        if not latest.exists():print('No EXP21 run yet');return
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
        if (out/'exp21.log').exists():print('\n'.join((out/'exp21.log').read_text(errors='replace').splitlines()[-36:]))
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
            log=out/'exp21.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP21 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
