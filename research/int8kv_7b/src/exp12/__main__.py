"""EXP12: isolated SGLang installation and local Qwen2.5-7B CH_A storage integration."""
import argparse,datetime,fcntl,hashlib,json,os,platform,re,shutil,subprocess,sys,tarfile,tempfile,time,urllib.request,zipfile
from pathlib import Path
from collections import Counter
BASE='https://developer.download.nvidia.com/compute/cuda/redist/'
REDIST={
'cuda_cccl':('12.8.90','0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b'),
'cuda_cudart':('12.8.90','8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68'),
'cuda_nvcc':('12.8.93','9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3')}
SGL_HASH='054f96cd9f80acc98de740cd6f79330d2e9b61c2efd0692da96f995a9f796821'
ROWS_HASH='791077e4cfd5de004769cc9ff6452e6ecb000c7fd6f6b358289d91cacebe50ad'
CAL_HASH='9c14a4cd4517f752110f5c893aba2bc162d5b212c4eebb50e43647c8ac9b68c3'
SG='0.5.4.post3'
REQUIREMENTS=['torch==2.8.0','torchvision==0.23.0','torchaudio==2.8.0','transformers==4.57.1',
              'numpy<2.3','setuptools<81','huggingface-hub<1','packaging','ninja','wheel']
GIB=2**30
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
def check_inputs(src,model):
    if not (model/'config.json').is_file() or not list(model.glob('*.safetensors')):raise ValueError('Missing local Qwen weights or config')
    cfg=read(model/'config.json')
    if (cfg['model_type'],cfg['num_hidden_layers'],cfg['num_key_value_heads'],cfg['hidden_size'])!=('qwen2',28,4,3584):
        raise ValueError('Expected Qwen2.5-7B-Instruct')
    if sha(src/'scales_64.pt')!=CAL_HASH:raise ValueError('EXP05 calibration hash mismatch')
    folder=src/'exp09_main_n128_b4'
    if (folder/'rows.json').is_file():b=(folder/'rows.json').read_bytes()
    else:
        path=next((x for x in [folder/'exp09_results.zip',Path('EXP09_results.zip')] if x.is_file()),None)
        if not path:raise FileNotFoundError('Place EXP09_results.zip in data disk root')
        with zipfile.ZipFile(path) as z:b=z.read('rows.json')
    if hashlib.sha256(b).hexdigest()!=ROWS_HASH:raise ValueError('EXP09 data hash mismatch')
    return [{'id':r['id'],'text':r['question']+'\n\nExplain your answer step by step.'} for r in json.loads(b)[:4]]
def verify(out):
    data={}
    warnings=[]
    cases=read(out/'prompts.json')
    native=read(out/'native_answers.json')
    if len(native)!=1 or len(native[0]['output_ids'])!=8:raise RuntimeError('Native smoke incomplete')
    for mode in ('reference','int8'):
        rows=read(out/(mode+'_answers.json'))
        if [r['id'] for r in rows]!=[r['id'] for r in cases] or any(len(r['output_ids'])!=16 for r in rows):
            raise RuntimeError('Missing engine outputs')
        events=[json.loads(s) for p in out.glob(mode+'.events.*.jsonl') for s in p.read_text().splitlines() if s.strip()]
        pools=[e for e in events if e['kind']=='pool']
        if len(pools)!=1:raise RuntimeError(f'{mode} expected one active custom pool, found {len(pools)}')
        pool=pools[0]
        dtype='torch.int8' if mode=='int8' else 'torch.bfloat16'
        if pool['dtype']!=dtype or pool['layers']!=28 or pool['payload']!=pool['slots']*28672*(1 if mode=='int8' else 2):
            raise RuntimeError('Unexpected realized pool')
        calls=[e for e in events if e['kind']=='write']
        if any(e['pool']!=pool['pool'] for e in events):raise RuntimeError('Pool changed during run')
        reads={(e['layer'],e['seq'],e['code']) for e in events if e['kind']=='read'}
        for i in range(28):
            layer=[c for c in calls if c['layer']==i]
            if len([c for c in layer if c['n']>1])<len(cases):raise RuntimeError(f'Layer {i} missing prefill writes')
            dec=[c for c in layer if c['n']==1]
            valid=[c for c in dec if all((i,c['seq'],k) in reads for k in ('k','v'))]
            if len(valid)<len(cases)*15:raise RuntimeError(f'Layer {i} missing decode readbacks ({len(valid)}). Check Triton path.')
        data[mode]={'pool':pool,'write_events':len(calls),'verified_read_events':len(reads),'rows':rows,
            'write_signatures':[(e['layer'],e['seq'],e['n'],e['k'],e['v']) for e in calls]}
    ref,cand=data['reference'],data['int8']
    if ref['pool']['slots']!=cand['pool']['slots']:raise ValueError('Pool capacity mismatch')
    sig0=ref.pop('write_signatures');sig1=cand.pop('write_signatures')
    if not sig0 or sig0!=sig1:warnings.append('Write histories differ')
    pairs=[]
    for a,b in zip(ref.pop('rows'),cand.pop('rows')):
        if a['prompt_ids']!=b['prompt_ids']:raise RuntimeError('Prompt mismatch')
        eq=[x==y for x,y in zip(a['output_ids'],b['output_ids'])]
        pairs.append({'id':a['id'],'matching_tokens':sum(eq),'first_mismatch':None if all(eq) else eq.index(False)+1})
    if not all(x['first_mismatch'] is None for x in pairs):warnings.append('Greedy token streams differ')
    data.update(validation='REVIEW' if warnings else 'PASS',warnings=warnings,pairs=pairs,matching_tokens=sum(x['matching_tokens'] for x in pairs),
        generated_tokens=sum(len(x['output_ids']) for x in read(out/'int8_answers.json')),write_traces_equal=sig0==sig1)
    return data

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

def private_cuda(home,cache,env):
    # Pinned NVIDIA redistributable components. No system symlink changes.
    def good(path):
        nv=path/'bin/nvcc'
        return nv.is_file() and (path/'include/cuda_runtime.h').is_file() and 'release 12.8,' in subprocess.check_output([str(nv),'--version'],text=True)
    for p in (Path('/usr/local/cuda-12.8'),home):
        if good(p) and (p!=home or (p/'.ok').exists()):return p
    for name,(version,digest) in REDIST.items():
        f=f'{name}-linux-x86_64-{version}-archive.tar.xz'
        target=cache/f
        if not target.exists() or sha(target)!=digest:
            print('Fetching NVIDIA',name,version,flush=True)
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(BASE+name+'/linux-x86_64/'+f,timeout=60) as src, target.open('wb') as dst:
                        shutil.copyfileobj(src,dst)
                    break
                except OSError:
                    if attempt==2:raise
                    time.sleep(3)
        if sha(target)!=digest:raise RuntimeError('NVIDIA archive hash mismatch: '+name)
    home.mkdir(exist_ok=True)
    for name,(version,digest) in REDIST.items():
        tar=cache/f'{name}-linux-x86_64-{version}-archive.tar.xz'
        # Verified, version-pinned NVIDIA archives. Copy their relative trees only.
        with tarfile.open(tar) as tf:
            for item in tf:
                p=Path(item.name)
                if p.is_absolute() or '..' in p.parts:raise ValueError('Invalid component path')
                if item.issym() or item.islnk():
                    link=Path(item.linkname)
                    base=home.joinpath(*p.parts[1:-1]) if item.issym() else home
                    if link.is_absolute() or not (base/link).resolve().is_relative_to(home.resolve()):raise ValueError('Invalid archive link')
        run_cmd(['tar','-xJf',tar,'--strip-components=1','--no-same-owner','-C',home],env,180)
    if not (home/'lib64').exists() and (home/'lib').exists():(home/'lib64').symlink_to('lib')
    if not good(home):raise RuntimeError('Private CUDA compiler not found')
    write(home/'.ok','cuda 12.8.1\n')
    return home

def isolate(root,work,cache,src,model,out):
    env=os.environ.copy()
    for key in list(env):
        if key.startswith(('PIP_','UV_','CONDA_','SGLANG_','EXP12_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
            env.pop(key,None)
    for key in ('PATH','LD_LIBRARY_PATH','LIBRARY_PATH','CPATH'):
        if key not in env:continue
        env[key]=os.pathsep.join(x for x in env[key].split(os.pathsep) if x and 'venv-int8kv' not in x and not re.search(r'/cuda(?:-\d[\d.]*)?/(bin|include|lib64|lib)$',x))
    tmp=cache/'tmp'
    tmp.mkdir(exist_ok=True)
    env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',
        TMPDIR=str(tmp),UV_CACHE_DIR=str(cache/'uv'),UV_LINK_MODE='copy',UV_HTTP_TIMEOUT='240',UV_HTTP_RETRIES='4',
        UV_CONCURRENT_DOWNLOADS='3',UV_CONCURRENT_INSTALLS='2',PIP_DISABLE_PIP_VERSION_CHECK='1',
        OMP_NUM_THREADS='4',MAX_JOBS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        TRITON_CACHE_DIR=str(work/'triton-cache'),TORCH_EXTENSIONS_DIR=str(work/'torch-extensions'),
        EXP12_MODEL=str(model),EXP12_SCALE=str(src/'scales_64.pt'),EXP12_OUT=str(out))
    return env

def setup(a,work,cache,env,stage):
    v=work/'venv'
    py=v/'bin/python'
    uv=v/'bin/uv'
    if not py.exists() or not (v/'bin/pip').exists():
        stage('create isolated Python environment')
        run_cmd([sys.executable,'-m','venv',v],env,180)
    env['VIRTUAL_ENV']=str(v)
    env['PATH']=str(v/'bin')+os.pathsep+env['PATH']
    env['PIP_REQUIRE_VIRTUALENV']='true'
    env['PIP_CONFIG_FILE']=os.devnull
    index=a.index
    if not uv.exists():
        stage('install uv into dedicated venv')
        run_cmd([py,'-m','pip','install','--no-cache-dir','--timeout','100','-i',index,'uv>=0.9,<0.12'],env,700)
    wheel=cache/f'sglang-{SG}-py3-none-any.whl'
    if not wheel.exists() or sha(wheel)!=SGL_HASH:
        stage('download SGLang '+SG)
        if wheel.exists():wheel.rename(cache/(wheel.name+'.unverified.'+str(time.time_ns())))
        run_cmd([py,'-m','pip','download','--no-deps','--no-cache-dir','--only-binary=:all:','-d',cache,'-i',index,'--timeout','120','sglang=='+SG],env,500)
    if sha(wheel)!=SGL_HASH:raise ValueError('SGLang SHA256 mismatch')
    marker=v/'.exp12-installed'
    fingerprint=hashlib.sha256(json.dumps([SGL_HASH,REQUIREMENTS]).encode()).hexdigest()
    if not marker.is_file() or marker.read_text()!=fingerprint:
        stage('install standalone torch 2.8 + SGLang and runtime dependencies')
        cmd=[uv,'--no-config','pip','install','--python',py,'--index-url',index,'--prerelease','if-necessary-or-explicit',wheel,*REQUIREMENTS]
        # PyPI upload dates keep legacy API dependencies from drifting into newer major versions.
        if index=='https://pypi.org/simple':cmd+=['--exclude-newer','2026-01-20']
        run_cmd(cmd,env,7200)
        run_cmd([uv,'--no-config','pip','check','--python',py],env,200)
        write(marker,fingerprint)
    stage('check private CUDA 12.8 toolchain')
    try:
        cuda=private_cuda(work/'cuda-12.8',cache,env)
    except OSError as e:
        print('NVIDIA download unavailable. Trying prebuilt + Triton path without local nvcc:',type(e).__name__)
        cuda=None
    if cuda:
        env.update(CUDA_HOME=str(cuda),CUDA_PATH=str(cuda),CUDACXX=str(cuda/'bin/nvcc'))
        env['PATH']=str(cuda/'bin')+':'+env['PATH']
        env['LD_LIBRARY_PATH']=str(cuda/'lib64')+':'+str(cuda/'lib')+':'+env.get('LD_LIBRARY_PATH','')
        run_cmd([cuda/'bin/nvcc','--version'],env,30)
    return py,cuda

def precheck(root,work,cache,src,model):
    if sys.version_info[:2]!=(3,10) or platform.machine()!='x86_64' or sys.platform!='linux':
        raise RuntimeError('Use original Linux x86_64 venv-int8kv Python 3.10')
    if not shutil.which('nvidia-smi') or not shutil.which('c++'):raise RuntimeError('Need nvidia-smi and c++')
    facts={'work_free_GiB':round(shutil.disk_usage(root).free/GIB,2),'cache_free_GiB':round(shutil.disk_usage(cache.parent).free/GIB,2),
           'python':sys.version.split()[0],'cache':str(cache),'venv':str(work/'venv')}
    print('Preflight',facts,flush=True)
    if not (work/'venv/.exp12-installed').exists():
        if facts['work_free_GiB']<10 or facts['cache_free_GiB']<10:print('WARNING: disk space may be insufficient for a fresh install')
    prompts=check_inputs(src,model)
    print('Local Qwen files, EXP05 calibration and EXP09 source rows OK',flush=True)
    return prompts,facts

def pack(out,success):
    name='exp12_results.zip' if success else 'exp12_diagnostics.zip'
    temp=out/(name+'.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.jsonl','.txt') and f.is_file():z.write(f,f.name)
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:raise RuntimeError('Output CRC mismatch')
    temp.replace(out/name)
    return out/name

def job(a,root,work,cache,src,model,out):
    stage_name='startup'
    def stage(s):
        nonlocal stage_name
        stage_name=s
        write(out/'stage.txt',s+'\n')
        print(time.strftime('%H:%M:%S'),s,flush=True)
    write(out/'status.txt','RUNNING\n')
    try:
        stage('input verification')
        prompts,facts=precheck(root,work,cache,src,model)
        write(out/'prompts.json',prompts)
        write(out/'protocol.json',dict(experiment='EXP12',run_sha256=sha(Path(sys.argv[0])),
          source_hash=ROWS_HASH,scale_hash=CAL_HASH,sglang_sha256=SGL_HASH,target_sglang=SG,
          requested=REQUIREMENTS,preflight=facts,engine='SGLang offline / TP1 / Triton / PyTorch sampler',
          scope='CH_A BF16 roundtrip vs INT8 resident, transient per-layer BF16 reads. No speed or task score.'))
        with zipfile.ZipFile(sys.argv[0]) as package:
            for name in ('engine_run.py','probe.py'):(out/name).write_bytes(package.read(name))
        env=isolate(root,work,cache,src,model,out)
        py,cuda=setup(a,work,cache,env,stage)
        write(out/'compiler.json',dict(private_cuda=str(cuda) if cuda else None,system_toolkit_modified=False))
        stage('CUDA and SGLang import check')
        run_cmd([py,out/'probe.py'],env,600)
        for mode in ('native','reference','int8'):
            stage('offline engine '+mode)
            run_cmd([py,'-u',out/'engine_run.py'],dict(env,EXP12_MODE=mode),1800)
        stage('verify layer coverage + storage + token streams')
        result=verify(out)
        write(out/'summary.json',result)
        state='SUCCESS' if result['validation']=='PASS' else 'REVIEW'
        summary=['EXP12 | SGLang offline | '+result['validation']]
        for name in ('reference','int8'):
            r=result[name]
            summary.append(f'{name}: {r["pool"]["dtype"]} | {r["pool"]["slots"]} slots | {r["pool"]["payload"] / 2**20:.3f} MiB | writes={r["write_events"]}, verified reads={r["verified_read_events"]}')
        summary.append(f'Greedy tokens matched {result["matching_tokens"]}/{result["generated_tokens"]} | write traces equal: {result["write_traces_equal"]}')
        summary.extend(result['warnings'])
        summary.append('Diagnostic readback and CPU hashes are enabled. No latency, accuracy or service-memory claims.')
        txt='\n'.join(summary)+'\n'
        write(out/'summary.txt',txt);print(txt,flush=True)
        file=pack(out,True)
        write(out/'status.txt',state+'\n')
        print(state,file,flush=True)
    except BaseException as e:
        import traceback
        traceback.print_exc()
        write(out/'error.json',dict(stage=stage_name,exception=type(e).__name__,message=str(e)[:600]))
        write(out/'status.txt','FAILED\n')
        file=pack(out,False)
        print('FAILED at',stage_name,'| Diagnostics',file,'| Also review the last lines of exp12.log',flush=True)
        raise SystemExit(1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='exp05_7B_20261213_231302_ob7rlcec')
    p.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    p.add_argument('--index',default='https://pypi.org/simple',choices=['https://pypi.org/simple','https://pypi.tuna.tsinghua.edu.cn/simple'])
    p.add_argument('--status',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd()
    folder=root/'exp12_sgl'
    work=folder/'runtime'
    cache=Path.home()/'.cache'/'int8kv-exp12'
    latest=folder/'latest'
    src=Path(a.source).resolve();model=Path(a.model).resolve()
    if a.status:
        if not latest.exists():print('No EXP12 run yet');return
        out=Path(latest.read_text().strip())
        if out.parent!=folder:raise RuntimeError('Invalid EXP12 path')
        print('Output',out)
        state=(out/'status.txt').read_text().strip() if (out/'status.txt').exists() else 'STARTING'
        print(state)
        if (out/'stage.txt').exists():print('Stage:',(out/'stage.txt').read_text().strip())
        if state in ('RUNNING','STARTING'):
            with open(folder/'active.lock','a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:print('Worker no longer active. Check exp12.log.')
        if (out/'exp12.log').exists():
            with (out/'exp12.log').open('rb') as f:
                f.seek(max(0,(out/'exp12.log').stat().st_size-14000))
                print('\n'.join(f.read().decode(errors='replace').splitlines()[-24:]))
        return
    if not a.worker:
        if not cache.parent.exists():cache.parent.mkdir(parents=True,exist_ok=True)
        precheck(root,work,cache,src,model)
        if a.check:return
        folder.mkdir(exist_ok=True)
        lock=open(folder/'active.lock','a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('EXP12 already active. Use --status.')
        if work.is_symlink() or (work/'venv').is_symlink() or cache.is_symlink():raise RuntimeError('Unexpected runtime symlink')
        if work.exists() and not (work/'.owned').exists():raise RuntimeError('Existing unrecognized runtime. Do not overwrite.')
        work.mkdir(exist_ok=True);write(work/'.owned','EXP12\n')
        cache.mkdir(exist_ok=True)
        out=Path(tempfile.mkdtemp(dir=folder,prefix='run_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')))
        write(latest,str(out))
        if not a.foreground:
            log=out/'exp12.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=(lock.fileno(),),
                   stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            print('EXP12 started. PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise RuntimeError('Invalid output path')
    job(a,root,work,cache,src,model,out)
if __name__=='__main__':main()
