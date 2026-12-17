"""Recalculate archived metrics locally, without initializing SGLang or the GPU.
Only run the supplied trusted app snapshots, never code from result archives.
"""
from pathlib import Path
import sys,zipfile,json,hashlib,runpy,tempfile,contextlib,io,subprocess
base=Path(__file__).resolve().parent
def check(ok,why):
    if not ok: raise RuntimeError(why)
def sha(b):
    return hashlib.sha256(b).hexdigest()
from build import ROOT, directory, pack, SNAPSHOTS

def check_directory(index):
    root=index.parent
    actual={p.name:sha(p.read_bytes()) for p in root.iterdir() if p!=index}
    expected={name:h for h,name in (line.split('  ',1) for line in index.read_text().splitlines())}
    check(actual==expected, 'Measurement files differ from '+str(index))

def audit(n, dest):
    app=pack(f'EXP{n}', dest)
    key=f'EXP{n}'
    folder=directory(key)/'raw'
    with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
        out=Path(d)
        if n in (22,23):
            data=folder/SNAPSHOTS[key]['source']
            index=data/'SHA256SUMS.txt'
            check(sha(index.read_bytes())==SNAPSHOTS[key]['raw'][data.name+'/SHA256SUMS.txt'],'Index mismatch')
            check_directory(index)
            p=json.loads((data/'plan.json').read_bytes())
            for path in data.glob('*.json'):
                if path.name not in {'summary.json','engine_parameters.json'}:
                    (out/path.name).write_bytes(path.read_bytes())
            for mode in p['order']:
                (out/(mode+'_config.json')).write_bytes((data/'engine_parameters.json').read_bytes())
            summary=json.loads((data/'summary.json').read_bytes())
            original=SNAPSHOTS[key]['original_status']
        else:
            with zipfile.ZipFile(folder/(key+'_results.zip')) as z:
                check(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'CRC or duplicate member')
                check(SNAPSHOTS[key]['original_app_sha256']==z.read('script.txt').decode().strip(),'Original package digest mismatch')
                p=json.loads(z.read('plan.json'))
                for name in z.namelist():
                    if name.endswith('.json') and name!='summary.json' and Path(name).name==name:
                        (out/name).write_bytes(z.read(name))
                original=z.read('status.txt').decode().strip()
                summary=json.loads(z.read('summary.json'))
                if n==26:rows=json.loads(z.read('rows.json'))
        check(not p['quick'],'Smoke')
        sys.argv=[str(app)]
        sys.path.insert(0,str(app))
        entry=runpy.run_path(str(app),run_name='offline_review')
        expected = entry['getplan'](False)
        if n==28: expected['no_profiler']=False
        check(expected==p,'Unexpected plan')
        state=entry['summarize'](out,p)
        check(state==original,'Completion state mismatch')
        check(json.loads((out/'summary.json').read_bytes())==summary,'Summary mismatch')
        if n==26:check(json.loads((out/'rows.json').read_bytes())==rows,'Answers mismatch')
    print(f'EXP{n} | verified | original status {state}',flush=True)

def main():
    if sys.flags.optimize:
        raise SystemExit('Use Python without -O')
    if len(sys.argv)==2:
        n=int(sys.argv[1])
        check(n in (21,22,23,24,25,26,27,28),'Unexpected experiment')
        with tempfile.TemporaryDirectory() as d:
            audit(n, Path(d))
        return
    subprocess.run([sys.executable,'-B',str(base/'check_tables.py')],check=True)
    subprocess.run([sys.executable,'-B',str(base/'check_public.py')],check=True)
    prompt=json.loads((directory('EXP05')/'raw/calibration/run.json').read_bytes())['prompts'][6]
    generate=runpy.run_path(str(ROOT/'int8kv/prompts.py'))['make_needle_prompt']
    text=generate(prompt['n_facts'],prompt['seed'])['prompt']
    check(sha(text.encode())==prompt['sha256'],'Generated input mismatch')
    count=0
    with tempfile.TemporaryDirectory() as d:
        for run, spec in SNAPSHOTS.items():
            if spec['source']:
                pack(run,Path(d))
            for name,digest in spec['raw'].items():
                p=directory(run)/'raw'/name
                check(sha(p.read_bytes())==digest, name+' mismatch')
                if p.suffix=='.csv': continue
                if p.name=='SHA256SUMS.txt':
                    check_directory(p)
                    count+=1
                    continue
                with zipfile.ZipFile(p) as z:
                    check(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),name)
                count+=1
    print(f'Validated {count} result sets and rebuilt all archived applications.',flush=True)
    for n in (21,22,23,24,25,26,27,28):
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(n)],check=True)
    for name in ('audit_metrics.py','audit_final.py'):
        subprocess.run([sys.executable,'-B',str(base/name)],check=True)
    print('All Phase 2 checks passed.')

if __name__=='__main__':
    main()
