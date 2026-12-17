"""EXP26: Paired GSM8K task evaluation in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import exp26_policy as policy
import task26,dispatch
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','EXP16_','PIP_','UV_','CONDA_','SGLANG_','EXP17_','EXP18_','EXP19_','EXP20_','EXP21_','EXP22_','EXP23_','EXP24_','EXP25_','EXP26_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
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
        EXP26_MODEL=str(model),EXP26_SCALE=str(src/'scales_64.pt'),EXP26_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    p.update(quick=quick,n=4 if quick else 256)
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
    rows=task26.choose(a.data,plan)
    print(len(rows),'paired GSM8K questions,',len(plan['excluded']),'old row IDs excluded. Data hash OK.')
def summarize(out,plan):
    def require(ok,msg):
        if not ok:raise RuntimeError(msg)
    kernel=read(out/'kernel_test.json');pair=read(out/'pair_test.json')
    require(len(kernel)==5 and kernel[-1]['slots']==14849 and all(x['write_equal'] and x['read_equal'] for x in kernel),'KV checks')
    require(len(pair)==5 and pair[-1]['slots']==14849 and all(x['full'] and x['active'] and x['untouched'] for x in pair),'Read checks')
    attn=read(out/'attention_checks.json')
    require([t['lengths'] for t in attn]==[[1],[63,64,65,129],[129]*4,[1025],[1087]*4,[4096],[8192],[3969,3969],[4031,4031],[8065],[3583]*4,[7103]*2],'Attention cases')
    synthetic=policy.report_checks(attn,plan)
    n=plan['n'];names=plan['names'];cap=plan['new_tokens']
    require(n==(4 if plan['quick'] else 256) and cap==1024 and names==['BF16','Cached'] and plan['order']==['native1','wide1'],'Protocol changed')
    rows=read(out/'selection.json')
    require(len(rows)==n and len({r['id'] for r in rows})==n and not (set(plan['excluded']) & {r['id'] for r in rows}),'Selection')
    first_cfg=None;sampling=None;stats={};checks=[];notes=[]
    for j,(arm,name) in enumerate(zip(plan['order'],names,strict=True)):
        fetch=lambda suffix:read(out/(arm+'_'+suffix+'.json'))
        pool=fetch('pool')
        require(pool['slots']==14849 and pool['layers']==28 and pool['dtype']==['torch.bfloat16','torch.int8'][j] and pool['kv_bytes']==14849*28672*(2-j),'Pool layout')
        cfg=fetch('config')
        if not j:first_cfg=cfg
        require(cfg==first_cfg and all(cfg.get(k)==v for k,v in plan['config'].items() if k!='model_path'),'Engine config mismatch')
        sp=fetch('sampling')
        if not j:sampling=sp
        eos=set(sp['eos'])
        require(eos and sp==sampling and sp==dict(eos=sorted(eos),temperature=0,cap=cap,batch_size=4,forced=False),'Sampling drift')
        data=fetch('rows')
        require(len(data)==n,'Missing outputs')
        for base,item in zip(rows,data,strict=True):
            require(all(base[k]==item[k] for k in ('id','question','gold')) and list(item['results'])==[name],'Pair mismatch')
            inputs=item['input_ids']
            require(0<len(inputs)<2048-cap and inputs==base.setdefault('input_ids',inputs),'Prompt mismatch')
            r=item['results'][name]
            ids=r['token_ids']
            require(1<=len(ids)<=cap and all(type(x)==int and x>=0 for x in ids) and not eos.intersection(ids[:-1]) and (len(ids)==cap or ids[-1] in eos),'EOS check')
            expected=task26.scored(r['text'],base['gold'],ids,ids[-1] in eos)
            require(r==dict(expected,finish=r['finish']),'Re-scoring mismatch')
            base.setdefault('results',{})[name]=r
        calls=fetch('calls')
        require(len(calls)==4+n//4,'Call count')
        for i,c in enumerate(calls):
            audit=i<4
            batch=data[:i+1] if audit else data[(i-4)*4:(i-3)*4]
            seqs=[[0]*3 for r in batch] if audit else [r['results'][name]['token_ids'] for r in batch]
            lens=[len(r['input_ids']) for r in batch]
            ex=list(task26.expected(lens,seqs))
            require(c==dict(ticket=i+1,mode=(0 if audit else 3) if j else -1,ids=[r['id'] for r in batch],audit=audit,expected=ex,observed=ex if j else None),'Schedule audit')
            if audit and j:
                b=i+1;live=fetch('live_'+str(b))
                require([t['layer'] for t in live]==list(range(28)) and all(t['batch']==b and t['cached_exact'] and t['parts']==32 and t['slots']==sum(lens)+b and t['direct']['numel']==b*28*128 for t in live),'Layer audit')
                checks.extend(live)
        vals=[r['results'][name] for r in data]
        count=sum(r['correct'] for r in vals)
        stats[name]=dict(correct=count,accuracy=count/n,cap=sum(r['hit_cap'] for r in vals),no_box=sum(r['numeric_box'] is None for r in vals))
        if stats[name]['cap'] or stats[name]['no_box']:notes.append(name+' has capped or unparseable outputs, counted as incorrect')
    gate=policy.report_checks(checks,plan)
    if any(t['fused_sglang']['relative_l2']>plan['review_limit'] for t in checks):notes.append('SGLang reference difference above review limit')
    comp=task26.paired(rows,*names)
    state='PASS_WITH_NOTES' if notes else 'PASS'
    lines=['EXP26 | '+('SMOKE ONLY' if plan['quick'] else 'FULL')+' | GSM8K paired free generation | validation '+state,
           f'{n} questions | {n*2} outputs | {len(checks)} live cached checks | EOS + last numeric box']
    for name,d in stats.items():
        lines.append(f"{name:8} {d['correct']}/{n} ({100*d['accuracy']:.3f}%) cap={d['cap']} no_box={d['no_box']}")
    lines.extend([f"Cached minus BF16 {comp['delta_pp']:+.3f} pp | BF16 only {len(comp['ref_only'])} | Cached only {len(comp['candidate_only'])} | exact two-sided McNemar p={comp['p_exact']:.6g}",
                  f"Different sequences {len(comp['different_sequences'])} | changed numeric boxes {len(comp['box_value_changes'])}",
                  'No claim of equivalence, online speed or isolated quantization effect.']+['NOTE '+v for v in notes])
    write(out/'rows.json',rows)
    write(out/'validation.txt',state+'\n')
    write(out/'summary.json',dict(n=n,quick=plan['quick'],scores=stats,paired=comp,synthetic=synthetic,live=gate,validation=state,notes=notes))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'SUCCESS'

def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp26.tmp'
    dest=out/('exp26_diagnostics.zip' if state=='FAILED' else 'exp26_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp26.log').exists():
            z.writestr('last_log.txt',(out/'exp26.log').read_bytes()[-16000:])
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
        write(out/'selection.json',task26.choose(a.data,plan))
        env=isolate(root,work,Path(os.getenv('INT8KV_CACHE', root/'.cache/int8kv')),src,model,out)
        env.update(VIRTUAL_ENV=str(v),CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),CUDACXX=str(cuda/'bin/nvcc'),
            PATH=str(v/'bin')+':'+str(cuda/'bin')+':'+env['PATH'],
            LD_LIBRARY_PATH=str(cuda/'lib64')+':'+str(cuda/'lib')+':'+env.get('LD_LIBRARY_PATH',''))
        with zipfile.ZipFile(sys.argv[0]) as z:
            for f in ('probe.py','bench.py','kv_ops.py','fusion.py','exp26_policy.py','dispatch.py','task26.py'):(out/f).write_bytes(z.read(f))
        for mode in ['probe']+plan['order']:
            (out/'control.bin').write_bytes(bytes(4096))
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP26_MODE=mode),10800)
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
    p.add_argument('--data',default='int8-kv-cache/data/gsm8k/test.jsonl')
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
    folder=root/'exp26_sgl'
    latest=folder/'latest'
    if a.collect:
        if not latest.is_file():raise SystemExit('No EXP26 run yet')
        out=Path(latest.read_text().strip())
        if out.parent!=folder:raise ValueError('Unexpected output path')
        if not (out/'status.txt').exists():raise SystemExit('Starting, check --status')
        state=(out/'status.txt').read_text().strip()
        if state not in ('SUCCESS','FAILED'):raise SystemExit('Still running, check --status')
        kind='results' if state=='SUCCESS' else 'diagnostics'
        src=out/f'exp26_{kind}.zip'
        if not src.is_file():raise SystemExit('Missing archive, inspect exp26.log')
        with zipfile.ZipFile(src) as archive:
            if archive.testzip() is not None or archive.read('status.txt').decode().strip()!=state:raise RuntimeError('Archive failed validation')
            brief=json.loads(archive.read('plan.json'))['quick']
        name='EXP26_'+('quick_' if brief else '')+kind
        dst=root/(name+'.zip')
        if dst.exists() and sha(src)!=sha(dst):dst=root/(name+'_'+out.name+'.zip')
        if not dst.exists():shutil.copyfile(src,dst)
        if sha(src)!=sha(dst):raise RuntimeError('Archive mismatch')
        print('Verified',dst)
        return
    if a.status:
        if not latest.exists():print('No EXP26 run yet');return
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
        elif (out/'exp26.log').exists():print('\n'.join((out/'exp26.log').read_text(errors='replace').splitlines()[-36:]))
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
            log=out/'exp26.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP26 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
