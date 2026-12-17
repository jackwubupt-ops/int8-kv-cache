"""EXP28: Final decode, attention and retrieval audit in the existing EXP12 venv. No dependency installation."""
import argparse,datetime,fcntl,hashlib,json,math,os,platform,re,shutil,statistics,subprocess,sys,tempfile,time,zipfile
from pathlib import Path
import exp28_policy as policy
import dispatch,protocol28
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
        if key.startswith(('EXP12_','EXP13_','EXP14_','EXP15_','EXP16_','PIP_','UV_','CONDA_','SGLANG_','EXP17_','EXP18_','EXP19_','EXP20_','EXP21_','EXP22_','EXP23_','EXP24_','EXP25_','EXP26_','EXP27_','EXP28_')) or key in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CUDA_HOME','CUDA_PATH','CUDACXX','PYTHONSTARTUP'):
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
        EXP28_MODEL=str(model),EXP28_SCALE=str(src/'scales_64.pt'),EXP28_OUT=str(out))
    return env

def getplan(quick):
    with zipfile.ZipFile(sys.argv[0]) as z:p=json.loads(z.read('base.json'))
    p=protocol28.protocol(p,quick)
    if not all(p[k]==v for k,v in policy.LIMITS.items()):raise ValueError('Unexpected guard configuration')
    return p
def paths(root,a):
    work=root/'exp12_sgl/runtime';v=work/'venv'
    cuda=work/'cuda-12.8'
    if not (cuda/'bin/nvcc').is_file():cuda=Path('/usr/local/cuda-12.8')
    return work,v,cuda,Path(a.source).resolve(),Path(a.model).resolve()
def check(root,a,plan):
    work,v,cuda,src,model=paths(root,a)
    for item in [v/'bin/python',cuda/'bin/nvcc',src/'scales_64.pt',model/'config.json',model/'generation_config.json']:
        if not item.is_file():raise FileNotFoundError(f'Missing {item}. Keep the existing EXP12 environment.')
    if sha(src/'scales_64.pt')!=plan['calibration']:raise ValueError('Original scales_64.pt expected')
    if not list(model.glob('*.safetensors')):raise ValueError('Local model shards missing')
    print('Found EXP12 venv, CUDA 12.8, weights and matching calibration. No downloads.',flush=True)
    print('Protocol:', 'SMOKE ONLY' if plan['quick'] else 'FULL', '| launches:',len(plan['order']),flush=True)
    print('Performance cases:',len(plan['perf_indices']),'| retrieval pairs:',len(protocol28.selection(plan)))
    with zipfile.ZipFile(sys.argv[0]) as z:
        for name in ('fusion','kv_ops'):
            if hashlib.sha256(z.read(name+'.py')).hexdigest()!=plan[name+'_sha256']:raise ValueError('Frozen kernel integrity')
    print('Same 14848 slots. Native/Cached. GPU and counters checked during execution.')
def summarize(out,plan):
    def require(ok,msg):
        if not ok:raise RuntimeError(msg)
    kernel=read(out/'kernel_test.json');pair=read(out/'pair_test.json')
    require(len(kernel)==5 and kernel[-1]['slots']==14849 and all(x['write_equal'] and x['read_equal'] for x in kernel),'KV checks')
    require(len(pair)==5 and pair[-1]['slots']==14849 and all(x['full'] and x['active'] and x['untouched'] for x in pair),'Read checks')
    attn=read(out/'attention_checks.json')
    require([t['lengths'] for t in attn]==[[1],[63,64,65,129],[129]*4,[1025],[1087]*4,[4096],[8192],[3969,3969],[4031,4031],[8065],[3583]*4,[7103]*2],'Attention cases')
    synthetic=policy.report_checks(attn,plan)
    env=read(out/'environment.json')
    require(env['versions']==plan['versions'] and env['pool_hash']==plan['pool_sha256'] and env['cuda']=='12.8','Runtime drift')
    import protocol28 as pt
    from statistics import mean,median
    from collections import defaultdict
    idxs=plan['perf_indices'];rounds=len(plan['order'])//2
    notes=[];live={};prompts={};history={};timings=defaultdict(list);layers=defaultdict(list)
    if env['gpu']!='NVIDIA GeForce RTX 4090':notes.append('GPU differs from EXP27')
    model=None
    def check_call(x,l,b,n,m,ns):
        require(x['mode']==m and x['n']==n and len(x['output_ids'])==b and all(len(row)==n and
            all(type(v)==int and v>=0 for v in row) for row in x['output_ids']),'Generation shape or path')
        require(0<x['wall_s']<math.inf and math.isclose(x['tokens_s'],n*b/x['wall_s']),'Wall timing')
        if m>1 and n>1:require(x['ack']==[x['ticket'],m]+pt.schedule(l,b,n,ns),'Slot signature')
        return x['output_ids']
    def stats(x,n,b,tag,i):
        t=x['trace']
        require(t['ticket']==x['ticket'] and t['profile']==i,'Trace ID')
        v=pt.trace_stats(t,n,b,tag,x['mode'])
        require(v==x['stats'],'Trace recheck')
        return v
    for mode in plan['order']:
        arm=mode[:-1];rd=int(mode[-1]);wide=arm=='wide';m=3 if wide else 1
        fetch=lambda k:read(out/f'{mode}_{k}.json')
        cfg=fetch('config')
        if model is None:model=cfg['model_path']
        require(cfg==dict(plan['config'],model_path=model,stream_interval=1),'Engine config')
        pool=fetch('pool')
        require(pool['slots']==14849 and pool['layers']==28 and pool['dtype']==('torch.int8' if wide else 'torch.bfloat16')
                and pool['kv_bytes']==14849*28672*(1 if wide else 2),'Pool layout')
        if wide:
            for i in idxs+([10,11,12] if rd==1 else []):
                l,b,n=pt.spec(plan,i);q=fetch('live_'+str(i))
                require([v['layer'] for v in q]==list(range(28)) and all(v['batch']==b and v['slots']==b*(l+1)
                    and v['parts']==plan['parts'][i] and v['cached_exact'] for v in q),'Real-layer exactness')
                live[f'{mode}_{i}']=policy.report_checks(q,plan)
                if max(t['fused_sglang']['relative_l2'] for t in q)>plan['review_limit']:notes.append(f'{mode}/{i} reference threshold')
        rows=fetch('rows')
        require([r['index'] for r in rows]==(idxs[::-1] if rd%2==0 else idxs),'Missing or unordered shapes')
        for row in rows:
            i=row['index'];l,b,n=pt.spec(plan,i);ns=plan['parts'][i]
            require([row[k] for k in ('length','batch','n','ns')]==[l,b,n,ns],'Profile changed')
            require(row['prompt_hashes']==[pt.digest(x) for x in pt.perf_inputs(plan,i)],'Input mismatch')
            seq=check_call(row['plain'],l,b,n,m,ns)
            if history.setdefault((arm,i),seq)!=seq:notes.append(f'{mode}/{i} free output drift')
            if i<2 and not plan['quick'] and pt.digest(seq)!=plan['history'][arm][i]:notes.append(f'{mode}/{i} differs from EXP27')
            f=row['forward']
            require(check_call(f,l,b,n,m,ns)==seq,'Probe output drift')
            require(check_call(row['first'],l,b,1,m,ns)==[x[:1] for x in seq],'First step')
            st=stats(f,n,b,1,i)
            ttft=row['stream']['ttft_ms']
            if ttft is not None:require(0<ttft<math.inf and row['stream']['first_packet_tokens']==1 and row['stream']['frames']>1,'TTFT')
            wall=1000*row['plain']['wall_s']
            timings[arm,i].append(dict(st,wall_ms=wall,ttft_ms=ttft,one_token_call_ms=1000*row['first']['wall_s'],
                     instrumented_ms=f['wall_s']*1000,residual_ms=wall-st['prefill_forward_ms']-st['decode_window_ms']))
            require(sorted(v['mode'] for v in row['detail'])==([2,3] if wide else [1]),'Diagnostic modes')
            for dx in row['detail']:
                dm=dx['mode'];dseq=check_call(dx,l,b,8,dm,ns)
                if dm==m:require(dseq==[x[:8] for x in seq],'Diagnostic output')
                layers[dm,i].append(stats(dx,8,b,2,i)['us_per_layer'])
    groups={};lines=['EXP28 | '+('SMOKE ONLY' if plan['quick'] else 'FULL')+' | native BF16 vs Cached INT8',
        'A. CUDA stream ms/step after prefill. Negative latency delta favors Cached.',
        'input x batch + output | TPOT N/C | delta | forward-only N/C | wall throughput delta']
    def aggregate(values):
        return {k:mean(t[k] for t in values) if all(t[k]!=None for t in values) else None for k in values[0]}
    for i in idxs:
        l,b,n=pt.spec(plan,i);label=f'{l}x{b}'
        left,right=[timings[a,i] for a in ('native','wide')]
        r,c=aggregate(left),aggregate(right)
        for record in (r,c):record['wall_tok_s']=1000*b*n/record['wall_ms']
        delta=[100*(v['tpot_ms']/u['tpot_ms']-1) for u,v in zip(left,right,strict=True)]
        stage=['prefill_forward_ms','decode_window_ms','residual_ms','wall_ms']
        item=dict(BF16=r,Cached=c,paired_rounds=dict(BF16=left,Cached=right),
            tpot_delta_pct=100*(c['tpot_ms']/r['tpot_ms']-1),round_tpot_delta_pct=delta,
            direction='SMOKE_ONLY' if plan['quick'] else ('LOWER_ALL' if max(delta)<0 else 'HIGHER_ALL' if min(delta)>0 else 'MIXED'),
            wall_throughput_pct=100*(r['wall_ms']/c['wall_ms']-1),wall_delta_ms={k:c[k]-r[k] for k in stage},
            diagnostic_us_per_layer={name:aggregate(layers[dm,i]) for dm,name in [(1,'native'),(2,'staged'),(3,'cached')]})
        if None in (r['ttft_ms'],c['ttft_ms']):notes.append(f'{label} incomplete first-packet TTFT, see one-token proxy')
        if i<2 and not plan['quick']:
            item['vs_exp28_rate_pct']=[100*(t['wall_tok_s']/q-1) for t,q in zip((r,c),plan['reference_rates'][label])]
        groups[label]=item
        lines.append(f"{label} + {n} | {r['tpot_ms']:.3f}/{c['tpot_ms']:.3f} | {item['tpot_delta_pct']:+.2f}% {item['direction']} | {r['forward_decode_ms']:.3f}/{c['forward_decode_ms']:.3f} | {item['wall_throughput_pct']:+.2f}%")
    lines.append('B. Separate CUDA event diagnostics, us/layer incl KV write, early decode. Native / Staged / Cached')
    for label,g in groups.items():
        v=g['diagnostic_us_per_layer']
        lines.append(label+' | '+' / '.join('%.2f'%a['attention_with_write'] for a in v.values())+
                     ' | staged restore %.2f'%v['staged']['restore'])
    data=[read(out/f'{a}1_needles.json') for a in ('native','wide')]
    cases=pt.selection(plan)
    locked=read(out/'retrieval_plan.json')
    require(len(locked)==len(cases) and all(all(row.get(k)==v for k,v in manifest.items()) for row,manifest in zip(data[0],locked)), 'Retrieval manifest drift')
    require(len(data[0])==len(data[1])==len(cases),'Retrieval count')
    comparison=[]
    for (i,d,j),r,c in zip(cases,*data,strict=True):
        l,b,n=pt.spec(plan,i)
        require(all(r[k]==c[k] for k in ('id','account','seed','length','rep','depth','gold','prompt_sha256','eos','start_0based','other_records')),'Unpaired retrieval')
        require(r['id']==f'{l}-{d}-{j}' and (r['length'],r['depth'],r['rep'])==(l,d,j) and 0<r['start_0based']<l,'Needle ordering')
        entry=dict(id=r['id'],length=l,depth=d)
        for a,x,m in [('native',r,1),('wide',c,3)]:
            seq=check_call(x['output'],l,b,n,m,plan['parts'][i])[0]
            require(x['stop_index']==next((k for k,t in enumerate(seq) if t in x['eos']),n),'EOS position')
            score=pt.score(x['text'],x['gold'])
            require(all(v==x[k] for k,v in score.items()),'Score mismatch')
            entry[a]=score
        comparison.append(entry)
    require(len(set(r['prompt_sha256'] for r in data[0]))==len(cases),'Duplicate inputs')
    def quality(rows):return {k:pt.paired(rows,k) for k in ('exact','unique_code_correct','format_ok')}
    quality_grid={}
    lines.append('C. Synthetic retrieval, BF16/Cached | exact format | code-only | pairs')
    for l in pt.LENGTHS:
        sub=[v for v in comparison if v['length']==l]
        q=quality(sub);q['depth']={d:quality([v for v in sub if v['depth']==d]) for d in plan['depths']}
        quality_grid[l]=q
        lines.append(f"{l} | {q['exact']['BF16']}/{q['exact']['Cached']} | {q['unique_code_correct']['BF16']}/{q['unique_code_correct']['Cached']} | {len(sub)}")
    write(out/'retrieval_pairs.json',comparison)
    prof=read(out/'profilers.json')
    for k,v in prof.items():
        lines.append(k+' '+v['status'])
        if v['status'] not in ('CAPTURED','SKIPPED'):notes.append(k+' '+v['status'])
    if (out/'resumed_from.txt').exists():notes.append('Engine stages resumed from previous run')
    if not plan['quick']:
        lines.append('Attribution: Cached minus native, ms per full call. Separate timing runs, residual includes noise.')
        for label in ['3520x4','7040x2','3072x4']:
            q=groups[label]['wall_delta_ms']
            lines.append(label+' | '+' '.join(f'{k}={v:+.2f}' for k,v in q.items()))
    lines+=['Primary: 3072x4 TPOT, 512 outputs (full only). First packet, one-token call and forward events are separate.',
            'Residual uses different calls and is not a direct IPC or launch measurement. Retrieval is synthetic.']
    if notes:lines+=['NOTE '+v for v in notes]
    validation='PASS_WITH_NOTES' if notes else 'PASS'
    lines.append('Validation '+validation)
    write(out/'validation.txt',validation+'\n')
    write(out/'summary.json',dict(quick=plan['quick'],primary=groups['3072x4'],groups=groups,live=live,preflight=synthetic,
        validation=validation,notes=notes,profiles=prof,quality=quality_grid,total=quality(comparison)))
    write(out/'summary.txt','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return 'SUCCESS'

def profilers(out,py,env,plan):
    import csv
    result={}
    def record(k,status,**extra):
        result[k]=dict(status=status,**extra);write(out/'profilers.json',result)
        print('Optional',k,status,flush=True)
    write(out/'profilers.json',{})
    if plan['quick'] or plan['no_profiler']:
        record('optional','SKIPPED');return
    tools=[shutil.which('ncu',path=env['PATH']),str(Path(env['CUDA_HOME'])/'bin/ncu'),'/usr/local/cuda/bin/ncu']
    tools+=sorted(map(str,Path('/opt/nvidia').glob('nsight-compute/*/ncu')),reverse=True)
    binary=next((p for p in tools if p and Path(p).is_file() and os.access(p,os.X_OK)),None)
    for kind,idx in [('kineto',5),('ncu',6)]:
        if idx==6 and not binary:
            record(kind,'NOT_FOUND');continue
        for arm in ('native','wide'):
            mode=arm+str(idx);key=kind+'_'+arm
            write(out/'stage.txt',key+'\n')
            (out/'control.bin').write_bytes(bytes(262144))
            cmd=[str(py),'-u',str(out/'bench.py')]
            csvpath=out/(key+'.csv')
            if idx==6:
                metrics=','.join(['gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum',
                   'dram__throughput.avg.pct_of_peak_sustained_elapsed','launch__registers_per_thread',
                   'sm__warps_active.avg.pct_of_peak_sustained_active'])
                cmd=[binary,'--target-processes','all','--profile-from-start','off','--clock-control','none',
                     '--metrics',metrics,'--page','raw','--csv','--log-file',str(csvpath)]+cmd
            log=out/(key+'_log.txt')
            print(time.strftime('%H:%M:%S'),key,'separate profiling worker',flush=True)
            try:
                with log.open('w') as f:
                    proc=subprocess.Popen(cmd,env=dict(env,EXP28_MODE=mode),start_new_session=True,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
                    try:rc=proc.wait(timeout=420)
                    except subprocess.TimeoutExpired:
                        import signal
                        try:os.killpg(proc.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        proc.wait()
                        record(key,'TIMEOUT');continue
                text=log.read_text(errors='replace')
                if idx==5:
                    files=sorted(out.glob(mode+'_kernels_*.json'))
                    groups={}
                    for file in files:
                        v=read(file)['kernels_us']
                        groups[file.stem]=[dict(kernel=k,calls=len(a),mean_us=statistics.mean(a),sum_us=sum(a))
                            for k,a in sorted(v.items(),key=lambda kv:-sum(kv[1])) if a]
                    ok=rc==0 and len(groups)==(4 if arm=='wide' else 2) and all(groups.values())
                    record(key,'CAPTURED' if ok else 'UNAVAILABLE',rc=rc,kernels=groups)
                else:
                    report=csvpath.read_text(errors='replace') if csvpath.exists() else ''
                    lines=list(csv.reader(report.splitlines()))
                    header=next((r for r in lines if 'Kernel Name' in r and 'dram__bytes_read.sum' in r),[])
                    valid=[]
                    if header:
                        for r in lines:
                            if len(r)!=len(header):continue
                            row=dict(zip(header,r))
                            try:
                                val=float(row['dram__bytes_read.sum'].replace(',',''))
                                if math.isfinite(val):valid.append(row['Kernel Name'])
                            except (ValueError,KeyError):pass
                    denied='ERR_NVGPUCTRPERM' in text+report
                    record(key,'NO_PERMISSION' if denied else ('CAPTURED' if rc==0 and valid else 'UNAVAILABLE'),
                           rc=rc,read_counter_rows=len(valid),kernels=valid)
                    if denied:break
            except Exception as e:
                record(key,'UNAVAILABLE',reason=str(e)[:400])

def pack(out,state):
    # The final archive state is explicit. Publish the external status only after CRC validation.
    tmp=out/'exp28.tmp'
    dest=out/('exp28_diagnostics.zip' if state=='FAILED' else 'exp28_results.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.txt','.csv') and f.name!='status.txt':z.write(f,f.name)
        if state=='FAILED' and (out/'exp28.log').exists():
            z.writestr('last_log.txt',(out/'exp28.log').read_bytes()[-16000:])
        z.writestr('status.txt',state+'\n')
    with zipfile.ZipFile(tmp) as z:
        if z.testzip()!=None or z.read('status.txt').decode().strip()!=state:raise RuntimeError('Pack verification failed')
    tmp.replace(dest)
    write(out/'status.txt',state+'\n')
    print(state,dest,flush=True)
def execute(root,a,out):
    plan=getplan(a.quick);plan['no_profiler']=a.no_profiler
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
            for f in ('probe.py','bench.py','kv_ops.py','fusion.py','exp28_policy.py','dispatch.py','protocol28.py','watch28.py'):(out/f).write_bytes(z.read(f))
        previous=read(out/'inputs.json') if (out/'inputs.json').exists() else None
        inputs=dict(model=str(model),scale=sha(src/'scales_64.pt'),script=sha(Path(sys.argv[0])),
                    model_files={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in model.iterdir()
                          if p.is_file() and p.suffix in ('.safetensors','.json')})
        if previous and previous!=inputs:raise RuntimeError('Resume inputs changed')
        write(out/'inputs.json',inputs)
        for mode in ['probe']+plan['order']:
            marker=out/(mode+'_done.json')
            if mode!='probe' and marker.exists():
                manifest=read(marker)
                if not manifest or not all(sha(out/f)==v for f,v in manifest.items()):raise RuntimeError('Stage digest mismatch')
                print('Verified completed stage',mode,flush=True)
                continue
            (out/'control.bin').write_bytes(bytes(262144))
            stage=mode
            write(out/'stage.txt',stage+'\n')
            print(time.strftime('%H:%M:%S'),stage,flush=True)
            run_cmd([py,'-u',out/('probe.py' if mode=='probe' else 'bench.py')],dict(env,EXP28_MODE=mode),10800)
            if mode!='probe':
                write(marker,{f.name:sha(f) for f in out.glob(mode+'_*.json') if f!=marker})
        stage='profiling'
        try:profilers(out,py,env,plan)
        except Exception as e:write(out/'profilers.json',{'optional':dict(status='UNAVAILABLE',reason=str(e)[:400])})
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
    p.add_argument('--no-profiler',action='store_true',help='Skip optional Kineto and Nsight runs. CUDA event traces stay enabled.')
    p.add_argument('--resume',action='store_true',help='Reuse hash-verified completed engine stages after interruption')
    p.add_argument('--quick',action='store_true',help='Short functional test only')
    p.add_argument('--check',action='store_true')
    p.add_argument('--status',action='store_true')
    p.add_argument('--collect',action='store_true',help='Verify and copy the latest completed archive into the working directory')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd()
    folder=root/'exp28_sgl'
    latest=folder/'latest'
    if a.collect:
        if not latest.is_file():raise SystemExit('No EXP28 run yet')
        out=Path(latest.read_text().strip())
        if out.parent!=folder:raise ValueError('Unexpected output path')
        if not (out/'status.txt').exists():raise SystemExit('Starting, check --status')
        state=(out/'status.txt').read_text().strip()
        if state not in ('SUCCESS','FAILED'):raise SystemExit('Still running, check --status')
        kind='results' if state=='SUCCESS' else 'diagnostics'
        src=out/f'exp28_{kind}.zip'
        if not src.is_file():raise SystemExit('Missing archive, inspect exp28.log')
        with zipfile.ZipFile(src) as archive:
            if archive.testzip() is not None or archive.read('status.txt').decode().strip()!=state:raise RuntimeError('Archive failed validation')
            brief=json.loads(archive.read('plan.json'))['quick']
        name='EXP28_'+('quick_' if brief else '')+kind
        dst=root/(name+'.zip')
        if dst.exists() and sha(src)!=sha(dst):dst=root/(name+'_'+out.name+'.zip')
        if not dst.exists():shutil.copyfile(src,dst)
        if sha(src)!=sha(dst):raise RuntimeError('Archive mismatch')
        print('Verified',dst)
        return
    if a.status:
        if not latest.exists():print('No EXP28 run yet');return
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
        elif (out/'exp28.log').exists():print('\n'.join((out/'exp28.log').read_text(errors='replace').splitlines()[-36:]))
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
        if a.resume:
            if not latest.is_file():raise SystemExit('No previous run')
            prev=Path(latest.read_text().strip())
            if prev.parent!=folder or not (prev/'inputs.json').is_file():raise SystemExit('Missing previous run metadata')
            if (prev/'status.txt').read_text().strip()=='SUCCESS':raise SystemExit('Already complete. Use --collect.')
            want=getplan(a.quick);want['no_profiler']=a.no_profiler
            if read(prev/'plan.json')!=want or read(prev/'inputs.json')['script']!=sha(Path(sys.argv[0])):raise SystemExit('Different flags or program. Start fresh.')
            shutil.copyfile(prev/'inputs.json',out/'inputs.json')
            for mode in want['order']:
                marker=prev/(mode+'_done.json')
                if not marker.is_file():break
                for fn,digest in read(marker).items():
                    if Path(fn).name!=fn or not fn.startswith(mode+'_') or not fn.endswith('.json') or sha(prev/fn)!=digest:
                        raise SystemExit('Bad resume file')
                    shutil.copyfile(prev/fn,out/fn)
                shutil.copyfile(marker,out/marker.name)
            write(out/'resumed_from.txt',prev.name)
        write(latest,str(out))
        if not a.foreground:
            log=out/'exp28.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],pass_fds=tuple(h.fileno() for h in handles),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            print('EXP28 started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:
        out=Path(a.worker)
        if out.parent!=folder:raise ValueError('Unexpected path')
    execute(root,a,out)
if __name__=='__main__':main()
