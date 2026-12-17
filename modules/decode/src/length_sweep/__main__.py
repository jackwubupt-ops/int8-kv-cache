"""EXP23: long-context CH_A versus native BF16 in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import exp23_policy as policy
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','EXP16_','PIP_','UV_','CONDA_','SGLANG_','EXP17_','EXP18_','EXP19_','EXP20_','EXP21_','EXP22_','EXP23_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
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
        EXP23_MODEL=str(model),EXP23_SCALE=str(src/'scales_64.pt'),EXP23_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    if quick:p.update(profiles=[[1920,4],[3968,2],[8064,1]],new_tokens=8,blocks=2,order=['native1','fused1'])
    p['quick']=quick
    if p['config']['context_length']!=8192 or p['config']['max_total_tokens']!=8192:raise ValueError('Wrong context or pool configuration')
    p['parts']=[dispatch.partitions(l,b,p['new_tokens']) for l,b in p['profiles']]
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
    require([t['lengths'] for t in attn]==[[1],[63,64,65,129],[129]*4,[1025],[1087]*4,[4096],[8192],[3969,3969],[4031,4031],[8065]],'Attention cases missing')
    synthetic=policy.report_checks(attn,plan)
    profiles=plan['profiles']
    blocks=plan['blocks']
    n=plan['new_tokens']
    rounds=1 if plan['quick'] else 4
    expected=['native1','fused1','fused2','native2','fused3','native3','native4','fused4'][:rounds*2]
    require(plan['order']==expected,'Unexpected protocol')
    warnings=['Smoke test only'] if plan['quick'] else []
    seen={};times=[];gates={};cfg=None
    for mode in expected:
        fused=mode.startswith('fused')
        rd=int(mode[-1])
        config=read(out/(mode+'_config.json'))
        if cfg is None:cfg=config
        require(config==cfg==dict(plan['config'],stream_interval=1),'Configuration changed')
        pool=read(out/(mode+'_pool.json'))
        require(pool['slots']==8193 and pool['layers']==28 and pool['kv_bytes']==8193*28672*(1 if fused else 2)
                and pool['dtype']==('torch.int8' if fused else 'torch.bfloat16'),'Wrong KV pool')
        if fused:require(pool['work_bytes']==4*28*128*132*4,'Workspace too small')
        rows=read(out/(mode+'_rows.json'))
        order=list(range(len(profiles)))
        if rd in (2,4):order.reverse()
        require([r['index'] for r in rows]==order,'Wrong profile order')
        ticket=0
        for row in rows:
            i=row['index'];l,b=profiles[i]
            require([row['length'],row['batch']]==[l,b],'Wrong shape')
            if fused:
                checks=read(out/f'{mode}_live_{i}.json')
                require([x['layer'] for x in checks]==list(range(28)) and all(x['batch']==b and x['slots']==(l+1)*b and x['parts']==plan['parts'][i] and x['grid']==dispatch.verify_step(l,b,1,(l+1)*b,x['parts']) and x['cached_exact'] and x['slab_bytes']==28*b*28*128*2 for x in checks),'Cached output mismatch')
                gates[f'{mode}_{i}']=policy.report_checks(checks,plan)
                if max(x['fused_sglang']['relative_l2'] for x in checks)>plan['review_limit']:warnings.append(f'{mode}/{i} SGLang threshold')
            anchor=row['warm'][0]['output_ids']
            key=(fused,i)
            digest=hashlib.sha256(json.dumps(anchor,separators=(',',':')).encode()).hexdigest()
            require(seen.setdefault(key,digest)==digest,'Output drift across launches')
            if not plan['quick'] and i<2 and digest!=plan['digests' if fused else 'native_digests'][i]:
                warnings.append(f'{mode} {l}/{b} differs from historical output')
            arms=[0,2,3] if fused else [0,1,1]
            for block in range(blocks):
                arms.extend(dispatch.call_order(i+(rd>=3),block) if fused else (1,1))
            calls=[row['probe']]+row['warm']+row['trials']
            require(len(row['warm'])==2 and [t['mode'] for t in calls]==arms,'Wrong arm order')
            for j,t in enumerate(calls):
                ticket+=1
                m=t['mode'];size=n if m else 3
                if fused:require(t['ack']==[ticket,m,size-1,b*sum(range(l+1,l+size))],'Wrong decode signature')
                else:require(t['ticket']==ticket,'Invalid native sequence')
                require(len(t['output_ids'])==b and all(len(v)==size for v in t['output_ids']) and 0<t['wall_s']<math.inf and math.isclose(t['tokens_s'],b*size/t['wall_s']),'Invalid timing')
                if m:require(t['output_ids']==anchor,'Output drift within launch')
                if j>=3:times.append((i,rd,m,b*n,t['wall_s'],arms[3+2*((j-3)//2)]))
    def rate(ts,m):
        g=[t for t in ts if t[2]==m]
        return sum(t[3] for t in g)/sum(t[4] for t in g)
    def diff(ts,ref):
        return 100*(rate(ts,3)/rate(ts,ref)-1)
    def stats(ts):
        shifts=[diff([t for t in ts if t[1]==r],2) for r in range(1,rounds+1)]
        native=[diff([t for t in ts if t[1]==r],1) for r in range(1,rounds+1)]
        order=[diff([t for t in ts if t[5]==first],2) for first in (2,3)]
        return dict(native=rate(ts,1),fused=rate(ts,2),cached=rate(ts,3),
            cached_vs_fused_pct=diff(ts,2),cached_vs_native_pct=diff(ts,1),
            vs_fused_per_round_pct=shifts,vs_native_per_round_pct=native,vs_fused_by_first_pct=order)
    lines=['EXP23 | tok/s | round deltas in % | REVIEWS are descriptive',
           'Input x B       Native    Fused   Cached    vs Fused  vs native    C/N by round']
    result=[]
    for i in list(range(len(profiles)))+[None]:
        label='%d x %d'%tuple(profiles[i]) if i is not None else 'Suite'
        s=stats([v for v in times if i is None or v[0]==i])
        result.append(dict(label=label,**s))
        lines.append(f"{label:12s} {s['native']:9.3f} {s['fused']:8.3f} {s['cached']:8.3f} {s['cached_vs_fused_pct']:+9.3f}% {s['cached_vs_native_pct']:+9.3f}%   "+' '.join(f'{v:+.3f}' for v in s['vs_native_per_round_pct']))
        for k in ['vs_fused_per_round_pct','vs_native_per_round_pct','vs_fused_by_first_pct']:
            if min(s[k])<=0<=max(s[k]):warnings.append(label+' mixed signs '+k)
    lines+=['Primary: Cached vs native BF16 at 8064 x 1. Other contrasts descriptive.',
            'Fixed shapes. No accuracy, memory or online serving claim.']+['REVIEW '+w for w in warnings]
    write(out/'summary.json',dict(primary=result[-2],profiles=result[:-1],suite=result[-1],warnings=warnings,preflight=synthetic,live=gates,timed_calls=len(times)))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'REVIEW' if warnings else 'SUCCESS'

def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp23.tmp'
    dest=out/('exp23_diagnostics.zip' if state=='FAILED' else 'exp23_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp23.log').exists():
            z.writestr('last_log.txt',(out/'exp23.log').read_bytes()[-16000:])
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
            for f in ('probe.py','bench.py','kv_ops.py','fusion.py','exp23_policy.py','dispatch.py'):(out/f).write_bytes(z.read(f))
        for mode in ['probe']+plan['order']:
            (out/'control.bin').write_bytes(bytes(4096))
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP23_MODE=mode),10800)
        stage='summary'
        write(out/'stage.txt','summary\n')
        write(out/'stage.txt',stage+'\n')
        state=summarize(out,plan)
        pack(out,state)
    except BaseException as e:
        import traceback
        traceback.print_exc()
        write(out/'error.json',dict(stage=stage,error=str(e)[:800]))
        try:pack(out,'FAILED')
        finally:write(out/'status.txt','FAILED\n')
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
    folder=root/'exp23_sgl'
    latest=folder/'latest'
    if a.status:
        if not latest.exists():print('No EXP23 run yet');return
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
        if (out/'summary.txt').exists():print((out/'summary.txt').read_text())
        elif (out/'exp23.log').exists():print('\n'.join((out/'exp23.log').read_text(errors='replace').splitlines()[-36:]))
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
            log=out/'exp23.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP23 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
