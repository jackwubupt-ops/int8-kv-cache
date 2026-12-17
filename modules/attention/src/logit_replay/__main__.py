"""EXP18: fixed-history SGLang replay in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import exp18_policy as policy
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','EXP16_','PIP_','UV_','CONDA_','SGLANG_','EXP17_','EXP18_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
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
        EXP18_MODEL=str(model),EXP18_SCALE=str(src/'scales_64.pt'),EXP18_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    if quick:
        p['profiles']=p['profiles'][1:2]
        p['anchors']=p['anchors'][1:2]
        p['new_tokens']=8
        p['anchors']=[[[a[:8] for a in m] for m in profile] for profile in p['anchors']]
    p['quick']=quick
    if not all(p[k]==v for k,v in policy.LIMITS.items()):raise ValueError('Unexpected guard configuration')
    for (_,b),group in zip(p['profiles'],p['anchors'],strict=True):
        if len(group)!=3 or not all(len(m)==b and all(len(a)==p['new_tokens'] for a in m) for m in group):raise ValueError('Bad archive')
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
    require([[r['length'],r['batch']] for r in rows]==plan['profiles'],'Missing profile')
    n=plan['new_tokens'];names=plan['names']
    warnings=[]; summaries=[]; events=[]; first=[]
    lines=['EXP18 | '+('quick' if plan['quick'] else 'full')+' | raw logits on archived Pair_buf histories',
           'input B   repeat/ref   staged/ref   fused/ref   fused/staged   top1 matches (including prefill)']
    if synthetic['nonexact']:warnings.append('Preflight attention not bitwise equal')
    comparisons=[(1,0),(2,0),(3,0),(3,2)]
    arms=plan['arms']
    for i,row in enumerate(rows):
        l,b=plan['profiles'][i]
        audit=read(out/f'live_{i}.json')
        require([x['layer'] for x in audit]==list(range(28)) and all(x['batch']==b and x['slots']==(l+1)*b for x in audit),'Invalid real attention checks')
        live=policy.report_checks(audit,plan)
        if live['nonexact']:warnings.append(f'{l}/{b} nonexact attention')
        if max(x['fused_sglang']['relative_l2'] for x in audit)>plan['review_limit']:warnings.append(f'{l}/{b} SGLang review limit')
        hist=plan['anchors'][i]
        require(len(row['calls'])==4,'Missing replay')
        traces=[];vocab=None
        for a,c in enumerate(row['calls']):
            t=4*i+a+1
            require(c==dict(ticket=t,mode=plan['sequence'][a],steps=n-1,slots=b*sum(range(l+1,l+n)),forced_ids=hist[0]),'Replay mismatch')
            obj=read(out/f'trace_{t}.json')
            if vocab is None:vocab=obj['vocab']
            require(obj['history_checked'] is True and obj['ticket']==t and obj['profile']==i and obj['arm']==a and
                    obj['mode']==plan['sequence'][a] and obj['vocab']==vocab,'Trace header changed')
            tr=obj['steps']
            require(len(tr)==n and all(len(step)==b for step in tr),'Missing prediction')
            for k,step in enumerate(tr):
                for j,u in enumerate(step):
                    require(u['anchor']==hist[0][j][k] and 0<=u['top1']<vocab and 0<=u['top2']<vocab and u['top1']!=u['top2']
                            and all(0<=u[x]<math.inf for x in ['margin','anchor_gap']),'Bad prediction')
            traces.append(tr)
        summary=dict(length=l,batch=b,live=live,comparisons={})
        archive_misses=sum(traces[0][k][j]['top1']!=hist[0][j][k] for k in range(n) for j in range(b))
        summary['ref_vs_archive_mismatches']=archive_misses
        if archive_misses:warnings.append(f'{l}/{b} Pair_buf top1 differs from EXP17b on {archive_misses} positions')
        for j in range(b):
            k=next((k for k in range(n) if len({arm[j][k] for arm in hist})>1),None)
            if k is None:continue
            old=[arm[j][k] for arm in hist]
            new=[traces[a][k][j] for a in [0,2,3]]
            match=old==[x['top1'] for x in new]
            first.append(dict(length=l,batch=b,id=plan['ids'][j],position=k+1,archived=old,replayed=new,reproduced=match))
            if not match:warnings.append(f'{l}/{b} first divergence changed for {plan["ids"][j]}')
        marks=[]
        for a,r in comparisons:
            key=arms[a]+'_vs_'+arms[r]
            vals=[];miss=0;pre=0
            for k in range(n):
                for j in range(b):
                    x,y=traces[a][k][j],traces[r][k][j]
                    v=x['versus'][arms[r]]
                    require(v['ref_top1']==y['top1'] and all(0<=v[f]<math.inf for f in ['kl','max_abs','ref_gap','candidate_gap_in_ref']),'Invalid paired metrics')
                    vals.append(v)
                    if x['top1']!=y['top1']:
                        miss+=1;pre+=int(k==0)
                        events.append(dict(length=l,batch=b,id=plan['ids'][j],position=k+1,comparison=key,
                                           reference=y,candidate=x))
            peak=max(v['max_abs'] for v in vals)
            summary['comparisons'][key]=dict(total=n*b,matches=n*b-miss,prefill_mismatches=pre,decode_mismatches=miss-pre,
                mean_kl_ref_to_candidate=statistics.mean(v['kl'] for v in vals),max_abs_logit_delta=peak,
                mean_decode_kl=statistics.mean(v['kl'] for v in vals[b:]),ties=sum(traces[a][k][j]['margin']==0 for k in range(n) for j in range(b)))
            if miss or (a==1 and peak!=0):warnings.append(f'{l}/{b} {key} changes: {miss} top1, max logit delta {peak:.6g}')
            marks.append(f'{n*b-miss}/{n*b}')
        summaries.append(summary)
        lines.append(f'{l:5} {b} '+''.join(f'{s:>13}' for s in marks))
    lines.append(f"Archived first-divergence cases reproduced: {sum(f['reproduced'] for f in first)}/{len(first)}")
    lines+=['WARNING '+x for x in warnings]
    lines.append('Forced tokens excluded from scoring. See first.json, flips.json and summary.json. No task accuracy or speed metric.')
    write(out/'first.json',first);write(out/'flips.json',events)
    write(out/'summary.json',dict(profiles=summaries,warnings=warnings,preflight=synthetic,revision=plan["revision"]))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'REVIEW' if warnings else 'SUCCESS'
def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp18.tmp'
    dest=out/('exp18_diagnostics.zip' if state=='FAILED' else 'exp18_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp18.log').exists():
            z.writestr('last_log.txt',(out/'exp18.log').read_bytes()[-16000:])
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
        env=isolate(root,work,Path(os.getenv('INT8KV_CACHE', root/'.cache/int8kv')),src,model,out)
        env.update(VIRTUAL_ENV=str(v),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),CUDACXX=str(cuda/'bin/nvcc'),
            PATH=str(v/'bin')+':'+str(cuda/'bin')+':'+env['PATH'],
            LD_LIBRARY_PATH=str(cuda/'lib64')+':'+str(cuda/'lib')+':'+env.get('LD_LIBRARY_PATH',''))
        with zipfile.ZipFile(sys.argv[0]) as z:
            for f in ('probe.py','bench.py','kv_ops.py','fusion.py','exp18_policy.py'):(out/f).write_bytes(z.read(f))
        (out/'control.bin').write_bytes(bytes(4096))
        for mode in ['probe']+plan['order']:
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP18_MODE=mode),2400)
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
    folder=root/'exp18_sgl'
    latest=folder/'latest'
    if a.status:
        if not latest.exists():print('No EXP18 run yet');return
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
        if (out/'exp18.log').exists():print('\n'.join((out/'exp18.log').read_text(errors='replace').splitlines()[-36:]))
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
            log=out/'exp18.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP18 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
