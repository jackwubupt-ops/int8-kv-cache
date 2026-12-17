"""EXP24: Batch scaling and fixed-buffer capacity in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import exp24_policy as policy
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','EXP16_','PIP_','UV_','CONDA_','SGLANG_','EXP17_','EXP18_','EXP19_','EXP20_','EXP21_','EXP22_','EXP23_','EXP24_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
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
        EXP24_MODEL=str(model),EXP24_SCALE=str(src/'scales_64.pt'),EXP24_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    if quick:p.update(new_tokens=8,blocks=1,order=['native1','same1','wide1'])
    p['quick']=quick
    p['parts']=[dispatch.partitions(l,b,p['new_tokens'],14848 if i>=7 else 8192) for i,(l,b) in enumerate(p['profiles'])]
    for mode in p['order']:
        for i in dispatch.indices(mode,quick):
            l,b=p['profiles'][i]
            dispatch.partitions(l,b,p['new_tokens'],dispatch.capacity(mode))
            if b+p['offsets'][i]>len(p['seeds']):raise ValueError('Missing seed')
    if sum(dispatch.allocation('wide1').values())>sum(dispatch.allocation('native1').values()):
        raise ValueError('INT8 named buffers over budget')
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
    print('Protocol:', 'SMOKE ONLY' if plan['quick'] else 'FULL', '| launches:',len(plan['order']),flush=True)
    for name in ['native1','same1','wide1']:
        print(name[:-1],dispatch.capacity(name),'slots, named buffers %.3f MiB'%(sum(dispatch.allocation(name).values())/2**20),flush=True)
def summarize(out,plan):
    def require(ok,msg):
        if not ok:raise RuntimeError(msg)
    kernel=read(out/'kernel_test.json');pair=read(out/'pair_test.json')
    require(len(kernel)==5 and kernel[-1]['slots']==14849 and all(x['write_equal'] and x['read_equal'] for x in kernel),'KV checks')
    require(len(pair)==5 and pair[-1]['slots']==14849 and all(x['full'] and x['active'] and x['untouched'] for x in pair),'Read checks')
    attn=read(out/'attention_checks.json')
    require([t['lengths'] for t in attn]==[[1],[63,64,65,129],[129]*4,[1025],[1087]*4,[4096],[8192],[3969,3969],[4031,4031],[8065],[3583]*4,[7103]*2],'Attention cases')
    synthetic=policy.report_checks(attn,plan)
    notes=[];gates={};seen={};prompts={};secs={};short={};budget={};count=0;first_count=0
    quick=plan['quick'];rounds=1 if quick else 4;n=plan['new_tokens'];reps=plan['blocks']
    order=['native1','same1','wide1','wide2','same2','native2','same3','native3','wide3','wide4','native4','same4']
    require(plan['order']==order[:rounds*3] and (n,reps)==((8,1) if quick else (64,2)),'Protocol changed')
    for mode in plan['order']:
        arm=mode[:-1];rd=int(mode[-1]);fused=arm!='native';cap=dispatch.capacity(mode)
        config=read(out/(mode+'_config.json'))
        require(config==dict(plan['config'],max_total_tokens=cap,stream_interval=1),'Config drift')
        pool=read(out/(mode+'_pool.json'))
        expected=dispatch.allocation(mode)
        require(pool['slots']==cap+1 and pool['layers']==28 and pool['dtype']==('torch.int8' if fused else 'torch.bfloat16'),'Pool shape')
        require(all(pool[k]==v for k,v in expected.items() if k!='output_bytes'),'Buffer accounting mismatch')
        budget[arm]=dict(logical_slots=cap,named_bytes=sum(expected.values()),**expected)
        rows=read(out/(mode+'_rows.json'))
        require([q['index'] for q in rows]==dispatch.indices(mode,quick),'Missing or unordered profiles')
        ticket=0;max_slab=0
        for row in rows:
            i=row['index'];l,b=plan['profiles'][i]
            require([row['length'],row['batch']]==[l,b] and row['offset']==plan['offsets'][i],'Wrong request group')
            ids=row['prompt_hashes']
            require(len(ids)==b and prompts.setdefault(i,ids)==ids,'Inputs differ across engines')
            if fused:
                checks=read(out/f'{mode}_live_{i}.json')
                ns=plan['parts'][i]
                require([x['layer'] for x in checks]==list(range(28)) and all(x['batch']==b and x['slots']==(l+1)*b and x['parts']==ns and x['grid']==dispatch.verify_step(l,b,1,(l+1)*b,ns,cap) and x['cached_exact'] and x['slab_bytes']==b*28*28*128*2 for x in checks),'Cached output mismatch')
                gates[f'{mode}_{i}']=policy.report_checks(checks,plan)
                max_slab=max(max_slab,checks[0]['slab_bytes'])
                if max(x['fused_sglang']['relative_l2'] for x in checks)>plan['review_limit']:notes.append(f'{mode}/{i} SGLang review threshold')
            anchor=row['warm'][0]['output_ids']
            require(seen.setdefault((arm,i),anchor)==anchor,'Output drift between restarts')
            calls=[row['probe']]+row['warm']+row['trials']
            require(len(row['warm'])==2 and [c['mode'] for c in calls]==([0,2,3]+[3]*reps if fused else [0]+[1]*(2+reps)),'Call order')
            def timing(c,size):
                require(0<c['wall_s']<math.inf and math.isclose(c['tokens_s'],b*size/c['wall_s']),'Invalid timing')
                require(len(c['output_ids'])==b and all(len(x)==size for x in c['output_ids']),'Token count')
            for t in calls:
                ticket+=1;m=t['mode'];size=n if m else 3
                if fused:require(t['ack']==[ticket,m,size-1,b*sum(range(l+1,l+size))],'Decode schedule')
                else:require(t['ticket']==ticket,'Native schedule')
                timing(t,size)
                if m:require(t['output_ids']==anchor,'Output drift within launch')
            key=arm,rd,i
            secs[key]=sum(t['wall_s'] for t in row['trials'])/reps
            count+=reps
            require(len(row['one_token'])==(reps if i<=2 else 0),'Short timing count')
            if i<=2:
                for t in [row['short_warm']]+row['one_token']:
                    timing(t,1)
                    require(t['output_ids']==[x[:1] for x in anchor],'First-token drift')
                short[key]=sum(t['wall_s'] for t in row['one_token'])/reps
                first_count+=reps
        require(max_slab==expected['output_bytes'],'Slab accounting')
    for a,b,c in [(3,4,7),(5,6,8)]:
        require(prompts[a]+prompts[b]==prompts[c] and len(set(prompts[c]))==len(prompts[c]),'Request sets differ')
    require(budget['wide']['named_bytes']<=budget['native']['named_bytes'],'Named-buffer budget exceeded')
    for i in dispatch.indices('same1',quick):
        require(seen['same',i]==seen['wide',i],'INT8 outputs changed with pool size')
    def compare(a,ia,b,ib):
        def durations(arm,ids):
            return [sum(secs[arm,r,i] for i in ids) for r in range(1,rounds+1)]
        x,y=durations(a,ia),durations(b,ib)
        tokens=n*sum(plan['profiles'][i][1] for i in ia)
        require(tokens==n*sum(plan['profiles'][i][1] for i in ib),'Unbalanced comparison')
        delta=[100*(xx/yy-1) for xx,yy in zip(x,y)]
        direction='SMOKE_ONLY' if quick else ('FASTER_ALL' if min(delta)>0 else 'SLOWER_ALL' if max(delta)<0 else 'MIXED')
        return dict(reference=a,reference_profiles=ia,candidate=b,candidate_profiles=ib,
            reference_tok_s=tokens*rounds/sum(x),candidate_tok_s=tokens*rounds/sum(y),
            delta_pct=100*(sum(x)/sum(y)-1),round_pct=delta,direction=direction)
    capacity={}
    for label,a,b,c in [('3520x4',3,4,7),('7040x2',5,6,8)]:
        capacity[label]={arm:compare(arm,[a,b],'wide',[c]) for arm in ['native','same','wide']}
        capacity[label]['equal_split_outputs']=seen['wide',a]+seen['wide',b]==seen['wide',c]
        if not capacity[label]['equal_split_outputs']:notes.append(label+' token sequences changed with batch size')
    controls={};proxy={}
    for i in dispatch.indices('native1',quick):
        label='%dx%d'%tuple(plan['profiles'][i])+'@'+str(plan['offsets'][i])
        controls[label]=dict(same_vs_native=compare('native',[i],'same',[i]),wide_vs_same=compare('same',[i],'wide',[i]))
        if i<=2:
            proxy[label]={}
            for arm in ['native','same','wide']:
                ts=[(arm,r,i) for r in range(1,rounds+1)]
                one=sum(short[k] for k in ts)/rounds
                total=sum(secs[k] for k in ts)/rounds
                proxy[label][arm]=dict(one_token_ms=one*1000,full_ms=total*1000,increment_ms_per_step=(total-one)*1000/(n-1))
    primary=capacity['3520x4']['native']
    validation='PASS_WITH_NOTES' if notes else 'PASS'
    lines=['EXP24 | '+('SMOKE ONLY' if quick else 'FULL')+' | offline fixed request sets',
           'Execution: COMPLETE','Validation: '+validation,'Performance (primary): '+primary['direction'],
           f'Full calls {count} | short diagnostic calls {first_count} | live layer checks {28*len(gates)}',
           'Named buffers only (not process peaks): '+', '.join(f"{k} {v['named_bytes']/2**20:.3f} MiB" for k,v in budget.items())]
    for label,d in capacity.items():
        for arm in ['native','same','wide']:
            v=d[arm]
            lines.append(f"{label} {arm} split -> wide packed: {v['reference_tok_s']:.3f} -> {v['candidate_tok_s']:.3f} tok/s  {v['delta_pct']:+.3f}%  {v['direction']}  rounds "+' '.join('%+.3f'%q for q in v['round_pct']))
    lines.append('Matched shapes: same INT8 vs BF16 | wide INT8 vs same INT8')
    for label,t in controls.items():
        lines.append(label+'  '+'   '.join(f"{v['delta_pct']:+.3f}% {v['direction']}" for v in t.values()))
    lines+=['NOTE '+t for t in notes]+['No task accuracy, GPU peak, kernel-only speed or online serving claim.']
    write(out/'validation.txt',validation+'\n')
    write(out/'summary.json',dict(execution='COMPLETE',validation=validation,performance=primary['direction'],
          primary=primary,capacity=capacity,matched=controls,proxy=proxy,notes=notes,named_buffers=budget,
          preflight=synthetic,live=gates,timed_calls=count,short_calls=first_count,quick=quick))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'SUCCESS'

def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp24.tmp'
    dest=out/('exp24_diagnostics.zip' if state=='FAILED' else 'exp24_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp24.log').exists():
            z.writestr('last_log.txt',(out/'exp24.log').read_bytes()[-16000:])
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
            for f in ('probe.py','bench.py','kv_ops.py','fusion.py','exp24_policy.py','dispatch.py'):(out/f).write_bytes(z.read(f))
        for mode in ['probe']+plan['order']:
            (out/'control.bin').write_bytes(bytes(4096))
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP24_MODE=mode),10800)
        stage='summary'
        write(out/'stage.txt',stage+'\n')
        state=summarize(out,plan)
        pack(out,state)
    except BaseException as e:
        import traceback
        traceback.print_exc()
        write(out/'validation.txt','INCOMPLETE - see diagnostics\n')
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
    p.add_argument('--collect',action='store_true',help='Verify and copy the latest completed archive into the working directory')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd()
    folder=root/'exp24_sgl'
    latest=folder/'latest'
    if a.collect:
        if not latest.is_file():raise SystemExit('No EXP24 run yet')
        out=Path(latest.read_text().strip())
        if out.parent!=folder:raise ValueError('Unexpected output path')
        if not (out/'status.txt').exists():raise SystemExit('Starting, check --status')
        state=(out/'status.txt').read_text().strip()
        if state not in ('SUCCESS','FAILED'):raise SystemExit('Still running, check --status')
        kind='results' if state=='SUCCESS' else 'diagnostics'
        src=out/f'exp24_{kind}.zip'
        if not src.is_file():raise SystemExit('Missing archive, inspect exp24.log')
        with zipfile.ZipFile(src) as archive:
            if archive.testzip() is not None or archive.read('status.txt').decode().strip()!=state:raise RuntimeError('Archive failed validation')
            brief=json.loads(archive.read('plan.json'))['quick']
        name='EXP24_'+('quick_' if brief else '')+kind
        dst=root/(name+'.zip')
        if dst.exists() and sha(src)!=sha(dst):dst=root/(name+'_'+out.name+'.zip')
        if not dst.exists():shutil.copyfile(src,dst)
        if sha(src)!=sha(dst):raise RuntimeError('Archive mismatch')
        print('Verified',dst)
        return
    if a.status:
        if not latest.exists():print('No EXP24 run yet');return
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
        if state=='SUCCESS' and (out/'summary.txt').exists():print((out/'summary.txt').read_text())
        elif (out/'exp24.log').exists():print('\n'.join((out/'exp24.log').read_text(errors='replace').splitlines()[-36:]))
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
            log=out/'exp24.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP24 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
