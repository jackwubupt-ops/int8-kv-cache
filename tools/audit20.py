"""Recompute offline throughput and memory measurements from data, without executing archive code."""
import argparse
import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def read_trials(path):
    entries = []
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None and len(set(z.namelist())) == len(z.namelist()), 'Bad ZIP')
        def read(name):
            return json.loads(z.read(name + '.json'))
        plan, saved = read('plan'), read('summary')
        check(z.read('status.txt').strip() in (b'REVIEW', b'SUCCESS'), 'Unfinished')
        check(plan['order'] == ['native1','fused1','fused2','native2'] and not plan['quick'], 'Wrong protocol')
        check(plan['new_tokens']==64 and plan['reps']==4 and len(plan['profiles'])==6, 'Wrong sizes')
        if 'environment.json' in z.namelist():
            check(read('environment')['versions']==plan['versions'], 'Version drift')
        configs = [read(m+'_config') for m in plan['order']]
        check(all(c==configs[0] for c in configs), 'Engine settings changed')
        signatures = {}
        for mode in plan['order']:
            variant = mode[:-1]
            pair = int(mode[-1])
            fused = variant=='fused'
            pool = read(mode+'_pool')
            check(pool['slots']==8193 and pool['kv_bytes']==8193*28*2*4*128*(1 if fused else 2), 'Pool')
            rows = read(mode+'_rows')
            order = list(range(6))
            check([v['index'] for v in rows]==(order if pair==1 else order[::-1]), 'Profile order')
            for rec in rows:
                i = rec['index']
                length,batch = plan['profiles'][i]
                check([length,batch]==[rec['length'],rec['batch']], 'Shape')
                mem = rec['memory']
                check(mem['scope']=='worker NVML MiB' and mem['samples']>=2, 'No comparable memory measurement')
                ids = rec['warm']['output_ids']
                check(len(ids)==batch and all(len(v)==64 for v in ids), 'Warmup length')
                digest = hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
                check(signatures.setdefault((variant,i), digest)==digest, 'Restart output differs')
                check(len(rec['trials'])==4 and ids==rec['memory_call']['output_ids'], 'Incomplete calls')
                for j,v in enumerate(rec['trials'],1):
                    secs = v['wall_s']
                    check(0<secs<math.inf and ids==v['output_ids'], 'Time or token drift')
                    check(math.isclose(v['tokens_s'],64*batch/secs), 'Rate mismatch')
                    if fused:
                        check(v['ack'][1:]==[2,63,batch*sum(range(length+1,length+64))], 'Fused dispatch')
                    entries.append(dict(profile=i,input_tokens=length,batch=batch,engine=mode,order_pair=pair,
                        trial=j,output_tokens=64*batch,seconds=secs,tokens_s=64*batch/secs,
                        separate_sample_max_mib=mem['max_mib'],samples=mem['samples'],output_sha256=digest))
    return entries,saved

def aggregate(rows):
    check(len(rows)==96,'Expected 96 timed calls')
    shapes=[(128,1),(1024,1),(128,4),(1024,4),(1920,1),(1920,4)]
    seen=set()
    signatures={}
    for r in rows:
        i,mode,j=int(r['profile']),r['engine'],int(r['trial'])
        check(mode in ('native1','native2','fused1','fused2') and int(r['order_pair'])==int(mode[-1]),'Order')
        check(0<=i<6 and shapes[i]==(int(r['input_tokens']),int(r['batch'])), 'Wrong profile')
        check(1<=j<=4 and (i,mode,j) not in seen, 'Missing or duplicate trial')
        seen.add((i,mode,j))
        secs=float(r['seconds'])
        size=64*shapes[i][1]
        check(int(r['output_tokens'])==size and 0<secs<math.inf and
              math.isclose(float(r['tokens_s']),size/secs), 'Invalid timing')
        check(int(r['samples'])>=2 and 0<float(r['separate_sample_max_mib'])<math.inf, 'Invalid sample')
        digest=r['output_sha256']
        check(signatures.setdefault((i,mode[:-1]),digest)==digest,'Output drift')
    result = []
    for i in range(6):
        group=[r for r in rows if int(r['profile'])==i]
        def select(name):
            return [r for r in group if r['engine'].startswith(name)]
        def rate(name):
            g=select(name)
            check(len(g)==(4 if name[-1].isdigit() else 8), 'Missing run')
            return sum(int(x['output_tokens']) for x in g)/sum(float(x['seconds']) for x in g)
        n,f=rate('native'),rate('fused')
        rec=dict(input_tokens=int(group[0]['input_tokens']),batch=int(group[0]['batch']),
            native_tok_s=n,fused_tok_s=f,delta_pct=100*(f/n-1))
        for j in ('1','2'):
            rec['ratio_'+j]=rate('fused'+j)/rate('native'+j)
            for m in ('native','fused'):
                peaks={float(x['separate_sample_max_mib']) for x in select(m+j)}
                check(len(peaks)==1, 'Memory belongs to one separate call')
                rec[m+'_mib_'+j]=peaks.pop()
            rec['saved_mib_'+j]=rec['native_mib_'+j]-rec['fused_mib_'+j]
        result.append(rec)
    return result

def export(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,help='Original EXP20_results.zip')
    ap.add_argument('--out',type=Path,help='Write two CSV files to this directory')
    a=ap.parse_args()
    if a.archive:
        rows,s=read_trials(a.archive)
    else:
        with (Path(__file__).resolve().parents[1]/'modules/decode/data/EXP20_trials.csv').open() as f:
            rows=list(csv.DictReader(f))
    results=aggregate(rows)
    for i,v in enumerate(results):
        if a.archive:
            orig=s['profiles'][i]
            for k in ['native_tok_s','fused_tok_s','delta_pct']:
                check(math.isclose(v[k],orig[k],abs_tol=1e-9),'Summary disagrees')
            check([v['saved_mib_1'],v['saved_mib_2']]==orig['sampled_worker_mib_saved'],'Memory disagrees')
        print('{input_tokens:4d} x {batch}: {delta_pct:+.3f}%   {ratio_1:.5f} / {ratio_2:.5f}   {saved_mib_1:g} / {saved_mib_2:g} MiB'.format(**v))
    def overall(mode):
        xs=[r for r in rows if r['engine'].startswith(mode)]
        return sum(int(x['output_tokens']) for x in xs)/sum(float(x['seconds']) for x in xs)
    print('Fixed suite pooled',overall('native'),overall('fused'),100*(overall('fused')/overall('native')-1))
    if a.out:
        a.out.mkdir(exist_ok=True,parents=True)
        export(a.out/'EXP20_trials.csv',rows)
        export(a.out/'EXP20_profiles.csv',results)
