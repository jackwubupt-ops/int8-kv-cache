"""EXP17b: offline SGLang benchmark in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import exp17b_policy as policy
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','EXP16_','PIP_','UV_','CONDA_','SGLANG_','EXP17_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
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
        EXP17_MODEL=str(model),EXP17_SCALE=str(src/'scales_64.pt'),EXP17_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    profiles=[[128,1],[128,4]] if quick else [[128,1],[1024,1],[128,4],[1024,4]]
    square=[[0,1,2],[1,2,0],[2,0,1],[2,1,0],[0,2,1],[1,0,2]]
    orders=[square[i:]+square[:i] for i in range(len(profiles))]
    if quick:orders=[square[:3] for _ in profiles]
    p.update(profiles=profiles,orders=orders,reps=3 if quick else 6,new_tokens=16 if quick else 64,quick=quick,
             names=['pair_buf','staged','fused'],oracle_limit=0.01,review_limit=0.01,hard_limit=0.05,
             decode_hash='9610de8c9234a8ab1c62afa9daff4c7e0a08dc848bd398e453f2258548eec98d',
             protocol='Within engine, 3 CH_A modes. Primary fused / staged; secondary fused / SGLang pair_buf. Nonstreaming after warmup.',
             adapter='Qwen GQA 28:4, FP32 reductions. Fused and staged use the same 64-token partition scheme. BF16 rounding after INT8 dequantization.')
    p.update(policy.LIMITS,revision="EXP17b")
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
    kernel=read(out/'kernel_test.json'); pair=read(out/'pair_test.json')
    require(len(kernel)==4 and all(k['write_equal'] and k['read_equal'] for k in kernel),'KV checks missing')
    require(len(pair)==4 and all(k['full'] and k['active'] and k['untouched'] for k in pair),'Read checks missing')
    attn=read(out/'attention_checks.json')
    require([t['lengths'] for t in attn]==[[1],[63,64,65,129],[129]*4,[1025],[1087]*4,[4096],[8192]],'Attention cases missing')
    synthetic=policy.report_checks(attn,plan)
    config=read(out/'cross_config.json')
    require(config==dict(plan['config'],model_path=config['model_path'],stream_interval=1),'Engine configuration changed')
    pool=read(out/'pool.json')
    require(pool['slots']==8193 and pool['layers']==28 and pool['dtype']=='torch.int8' and pool['kv_bytes']==8193*28672,'Pool mismatch')
    rows=read(out/'rows.json')
    require([[r['length'],r['batch']] for r in rows]==plan['profiles'],'Missing profile')
    n=plan['new_tokens'];names=plan['names']
    warnings=[]; summaries=[]; ticket=0
    if synthetic['nonexact']:warnings.append(f"Preflight: {synthetic['nonexact']}/7 nonexact; within diagnostic tolerances")
    lines=['EXP17b | '+('quick' if plan['quick'] else 'full')+' | single engine | output tokens/s',
           'input   B   pair_buf    staged     fused    fused/staged    fused/pair_buf    staged vs fused tokens']
    for i,row in enumerate(rows):
        l,b=plan['profiles'][i]
        audit=read(out/f'live_{i}.json')
        require([x['layer'] for x in audit]==list(range(28)),'Missing real attention checks')
        live=policy.report_checks(audit,plan)
        if live['nonexact']:warnings.append(f"{l}/{b}: {live['nonexact']}/28 nonexact layers; within diagnostic tolerances")
        max_rel={k:max(x[k]['relative_l2'] for x in audit) for k in ['fused_oracle','sglang_oracle','fused_sglang']}
        require(max_rel['fused_sglang']<=plan['hard_limit'],'Large live error')
        if max_rel['fused_sglang']>plan['review_limit']:warnings.append(f'{l}/{b} live difference above review threshold')
        if any(x['batch']!=b or x['slots']!=(l+1)*b for x in audit):warnings.append(f'{l}/{b} first decode scheduled differently')
        trials=row['trials']; warm=row['warm']
        digest=hashlib.sha256(json.dumps(warm[0]['output_ids'],separators=(',',':')).encode()).hexdigest()
        if not plan['quick'] and digest!=plan['exp13_baseline'][i]:warnings.append(f'{l}/{b} reference differs from archived output')
        order=[(j,m) for j,seq in enumerate([[0,1,2]]+plan['orders'][i]) for m in seq]
        require(len(warm)==3 and [(t['block'],t['mode']) for t in warm+trials]==order,'Inconsistent order')
        expected=b*(n-1)*(2*l+n)//2
        for t in warm+trials:
            ticket+=1; ids=t['output_ids']
            require(t['ticket']==ticket and len(ids)==b and all(len(x)==n for x in ids) and math.isfinite(t['wall_s']) and t['wall_s']>0,'Incomplete call')
            if ids!=warm[t['mode']]['output_ids']:warnings.append(f'Ticket {ticket} differs from same-mode warmup')
            if t['steps']!=n-1 or t['slots']!=expected:warnings.append(f'Ticket {ticket} scheduling changed')
        groups=[[t for t in trials if t['mode']==m] for m in range(3)]
        times=[[t['wall_s'] for t in group] for group in groups]
        rate=[len(a)*b*n/sum(a) for a in times]
        effects={}
        for num,den in ((2,1),(2,0),(1,0)):
            ratios=[a/bb for a,bb in zip(times[den],times[num])]
            key=names[num]+'_over_'+names[den]
            pairs=[(x,y) for a,bb in zip(groups[num],groups[den]) for x,y in zip(a['output_ids'],bb['output_ids'])]
            same=sum(x==y for a,bb in pairs for x,y in zip(a,bb))
            first=[next((j for j,(x,y) in enumerate(zip(a,bb),1) if x!=y),None) for a,bb in pairs[:b]]
            if same!=len(pairs)*n:warnings.append(f'{l}/{b} {key} token differences')
            effects[key]=dict(ratio=rate[num]/rate[den],wins=sum(x>1 for x in ratios),blocks=len(ratios),block_ratios=ratios,
                matching=same,total=len(pairs)*n,first_difference=first)
        summaries.append(dict(length=l,batch=b,rates=dict(zip(names,rate)),effects=effects,max_live_relative_l2=max_rel,direct=live))
        e=effects['fused_over_staged']
        lines.append(f'{l:5} {b:3} '+''.join(f'{r:10.2f}' for r in rate)+f'  {rate[2]/rate[1]:12.4f}x {rate[2]/rate[0]:14.4f}x    {e["matching"]}/{e["total"]}')
    lines.append(f"Preflight unequal elements: {synthetic['different']}/{synthetic['elements']}, max pair relative L2: {synthetic['max_pair_relative_l2']:.6g}")
    lines+=['WARNING '+x for x in warnings[:10]]
    if warnings:lines.append(f'{len(warnings)} warnings. Inspect summary.json before using timing results.')
    lines+=['Primary: fused / staged. Pair_buf uses SGLang attention. All arms store CH_A INT8. No native or peak memory claim.']
    write(out/'summary.json',dict(profiles=summaries,warnings=warnings,preflight=synthetic,revision=plan["revision"]))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'REVIEW' if warnings else 'SUCCESS'
def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp17.tmp'
    dest=out/('exp17b_diagnostics.zip' if state=='FAILED' else 'exp17b_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp17b.log').exists():
            z.writestr('last_log.txt',(out/'exp17b.log').read_bytes()[-16000:])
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
            for f in ('probe.py','bench.py','kv_ops.py','fusion.py','exp17b_policy.py'):(out/f).write_bytes(z.read(f))
        (out/'control.bin').write_bytes(bytes(4096))
        for mode in ['probe']+plan['order']:
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP17_MODE=mode),2400)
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
    folder=root/'exp17b_sgl'
    latest=folder/'latest'
    if a.status:
        if not latest.exists():print('No EXP17b run yet');return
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
        if (out/'exp17b.log').exists():print('\n'.join((out/'exp17b.log').read_text(errors='replace').splitlines()[-36:]))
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
            log=out/'exp17b.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP17b started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
