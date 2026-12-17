"""Data-only audit. Use Python 3.10+. Never execute model text."""
import sys,math,csv,json,zipfile,io,hashlib,itertools,re
from collections import Counter
from statistics import mean
from pathlib import Path
from build import directory, source, SNAPSHOTS
def sha(b):return hashlib.sha256(b).hexdigest()
def close(x,y):assert math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-10),(x,y)
def report(name,records):
    out=io.StringIO()
    w=csv.DictWriter(out,list(records[0]),lineterminator='\n')
    w.writeheader();w.writerows(records)
    p=directory('HumanEval' if name in ['HumanEval_scores.csv','EXP28_retrieval.csv'] else 'EXP28')/'data'/name
    if '--export' in sys.argv:p.write_bytes(out.getvalue().encode())
    else:assert p.read_bytes()==out.getvalue().encode(),name
def pair(a,b):
    l=sum(x and not y for x,y in zip(a,b,strict=True))
    r=sum(y and not x for x,y in zip(a,b,strict=True))
    return l,r,min(1.,2*sum(math.comb(l+r,j) for j in range(min(l,r)+1))/(2**(l+r)))
def data(name):
    z=zipfile.ZipFile(directory(name)/'raw'/(name+'_results.zip'))
    assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
    return z,lambda key:json.loads(z.read(key+'.json'))
def main():
    assert not sys.flags.optimize
    z,j=data('EXP28')
    s=j('summary');p=j('plan')
    assert not p['quick'] and s['notes']==['ncu NOT_FOUND'] and len(p['order'])==8
    assert s['validation']=='PASS_WITH_NOTES' and s['primary']==s['groups']['3072x4']
    assert len({sha((source(f'EXP{i}')/'fusion.py').read_bytes()) for i in range(24,29)})==1
    series={};trials=[];att=[];kr=[]
    for mode in p['order']:
        for f,h in j(mode+'_done').items():assert sha(z.read(f))==h
        arm='BF16' if mode.startswith('native') else 'Cached'
        for r in j(mode+'_rows'):
            l,b,n=r['length'],r['batch'],r['n'];key=f'{l}x{b}'
            a=r['forward']['trace']['forward_ms']
            assert len(a)==n
            t=(a[-1][1]-a[0][1])/(n-1)
            wall=1000*r['plain']['wall_s']
            forward=mean(y-x for x,y in a[1:])
            close(t,r['forward']['stats']['tpot_ms'])
            trials.append(dict(shape=key,output=n,round=int(mode[-1]),arm=arm,tpot_ms=t,forward_ms=forward,prefill_ms=a[0][1]-a[0][0],wall_ms=wall))
            series.setdefault((key,arm),[]).append((t,wall))
            for d in r['detail']:
                path={1:'native',2:'staged',3:'cached'}[d['mode']]
                samples=[v for st,layer,k,v in d['trace']['detail_us'] if k=='attention_with_write' and 2<=st<=7]
                assert len(samples)==168
                att.append(dict(shape=key,round=int(mode[-1]),path=path,attention_with_write_us=mean(samples)))
    assert len(trials)==80 and len(att)==120
    for key,v in s['groups'].items():
        a,b=[series[key,arm] for arm in ('BF16','Cached')]
        assert len(a)==len(b)==4
        close(100*(mean(x[0] for x in b)/mean(x[0] for x in a)-1),v['tpot_delta_pct'])
        close(100*(sum(x[1] for x in a)/sum(x[1] for x in b)-1),v['wall_throughput_pct'])
        for path,u in v['diagnostic_us_per_layer'].items():
            close(mean(r['attention_with_write_us'] for r in att if r['shape']==key and r['path']==path),u['attention_with_write'])
    for i,shape in enumerate(['3520x4','7040x2']):
        for mode,arm,kernels in [(1,'native',['_fwd_grouped_kernel_stage1','_fwd_kernel_stage2']),(2,'wide',['_parts','_combine','_kv_pair','_write']),(3,'wide',['_parts','_combine','_write'])]:
            raw=j(f'{arm}5_kernels_{i}_{mode}')
            assert raw['decode_step']==3
            for name in kernels:
                ts=raw['kernels_us'][name];assert len(ts)==28
                kr.append(dict(shape=shape,path={1:'BF16',2:'Staged',3:'Cached'}[mode],kernel=name,calls=28,mean_us=mean(ts)))
    report('EXP28_trials.csv',trials);report('EXP28_attention.csv',att);report('EXP28_kernels.csv',kr)
    retrieval=[]
    for left,right in zip(j('native1_needles'),j('wide1_needles'),strict=True):
        assert all(left[k]==right[k] for k in ['id','prompt_sha256','length','depth','gold'])
        assert all(re.fullmatch(r'CODE=[0-9]{8}',r['text'].strip()) for r in (left,right))
        retrieval.append(dict(case_id=left['id'],length=left['length'],depth=left['depth'],BF16=int(left['text'].strip()=='CODE='+left['gold']),Cached=int(right['text'].strip()=='CODE='+left['gold'])))
    assert len(retrieval)==len(set(x['case_id'] for x in retrieval))==150
    for length,counts in [(512,(50,50)),(4096,(48,48)),(8064,(50,42))]:
        a,b=[[x[k] for x in retrieval if x['length']==length] for k in ('BF16','Cached')]
        assert len(a)==50 and (sum(a),sum(b))==counts
        close(pair(a,b)[2],s['quality'][str(length)]['exact']['mcnemar_p'])
        print('Retrieval',length,counts,pair(a,b))
    report('EXP28_retrieval.csv',retrieval)
    z,j=data('HumanEval')
    h=j('protocol');results=j('scores');raw=j('predictions');metric=j('metrics')
    assert h['package_sha256']==SNAPSHOTS['HumanEval']['original_app_sha256']
    assert h['inputs']['calibration_sha256']==p['calibration']
    assert h['task_ids']==list(raw)==list(results)==[f'HumanEval/{i}' for i in range(164)]
    assert metric['reference_pass']==164
    modes=['BF16','TH_A','CH_A']
    assert h['policies']==modes
    t=list(csv.DictReader(io.StringIO(z.read('scores.csv').decode())))
    assert len(t)==492
    for line,(tid,m) in zip(t,itertools.product(results,modes),strict=True):
        r=results[tid][m];v=raw[tid][m]
        assert line['task_id']==tid and line['policy']==m
        assert v['eos'] and not r['capped'] and len(v['tokens'])==r['tokens']<=1024
        assert r['extracted'] in v['text']
        assert r['passed']==(r['status']=='pass') and line['status']==r['status'] and str(r['passed'])==line['passed']
    for m,total in zip(modes,[133,134,132]):
        assert sum(r[m]['passed'] for r in results.values())==metric['policies'][m]['correct']==total
    for a,b in itertools.combinations(modes,2):
        u=metric['pairs'][b+' minus '+a]
        x,y,prob=pair(*[[r[m]['passed'] for r in results.values()] for m in (a,b)])
        assert (x,y)==(len(u['left_only']),len(u['right_only']))
        close(prob,u['exact_mcnemar_p'])
        print('HumanEval',a,b,x,y,prob)
    report('HumanEval_scores.csv',[dict(task_id=tid,**{m:results[tid][m]['status'] for m in modes}) for tid in results])
    _,j=data('EXP09')
    assert len(j('rows'))==128
    assert [sum(r['results'][m]['correct'] for r in j('rows')) for m in modes]==[114,112,115]
    print('EXP28 and HumanEval checks passed. No model output executed in this audit.')
if __name__=='__main__':main()
