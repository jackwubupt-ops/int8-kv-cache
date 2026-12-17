"""Independent checks for the release review. Python 3.10+, standard library only."""
import math,json,zipfile,hashlib,csv,statistics,io,re
from pathlib import Path
from decimal import Decimal
from collections import Counter,defaultdict
from build import directory, source
def read(n,k):
    with zipfile.ZipFile(directory(f'EXP{n}')/'raw'/f'EXP{n}_results.zip') as z:
        return json.loads(z.read(k+'.json'))
def digest(x):return hashlib.sha256(json.dumps(x).encode()).hexdigest()
def check(a,b):assert math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10),(a,b)
def delta(x,y):return 100*(sum(x)/sum(y)-1)
def csv_bytes(rows):
    h=io.StringIO(newline='')
    w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    return h.getvalue().encode('utf-8-sig')
def recompute():
    # The entry points differ for fixed-length and EOS-aware workloads.
    assert len({(source(f'EXP{i}')/'fusion.py').read_bytes() for i in range(24,28)})==1
    assert len({read(i,'plan')['calibration'] for i in range(24,28)})==1
    p=read(27,'plan');summary=read(27,'summary')
    assert p['profiles']==[[3520,4],[7040,2],[2112,4]] and p['blocks']==4 and p['new_tokens']==64
    names={1:'BF16',3:'Cached',4:'Compact'}
    times=defaultdict(list);trials=[];pairs=[];checks=0;equal_tokens=0;history={};prompts={}
    for launch,mode in enumerate(p['order'],1):
        rnd=int(mode[-1]);native=mode.startswith('native')
        for row in read(27,mode+'_rows'):
            i=row['index'];length,b=p['profiles'][i]
            assert (row['length'],row['batch'])==(length,b)
            assert row['prompt_hashes']==prompts.setdefault(i,row['prompt_hashes'])
            if i<2:
                prior=next(v for v in read(25,mode+'_rows') if v['index']==7+i)
                assert prior['prompt_hashes']==row['prompt_hashes']
                assert prior['warm'][0]['output_ids']==row['warm'][0]['output_ids']
            ns=[64,128,64][i]
            old=[min(ns,math.ceil((length+step)*b/64)) for step in range(1,64)]
            new=[math.ceil((length+step)/64) for step in range(1,64)]
            assert min(old)==max(old) and min(new)==max(new)
            if not native:
                layers=read(27,mode+'_live_'+str(i))
                assert [x['layer'] for x in layers]==list(range(28))
                for layer in layers:
                    assert layer['cached_exact'] and layer['compact_exact']
                    assert (layer['grid'],layer['compact_grid'])==(old[0],new[0])
                    checks+=1
            t=row['trials'];assert len(t)==(4 if native else 8)
            for j,x in enumerate(t):
                m=x['mode'];ids=x['output_ids'];secs=x['wall_s']
                assert (m==1 if native else m in (3,4))
                assert len(ids)==b and all(len(seq)==64 for seq in ids)
                assert ids==history.setdefault((native,i),ids)==row['warm'][0]['output_ids']
                assert 0<secs<math.inf
                check(x['tokens_s'],b*64/secs)
                grid=None
                if not native:
                    grid=(old if m==3 else new)[0]
                    assert x['ack'][1:]==[m,63,b*sum(range(length+1,length+64)),63*grid]
                times[i,rnd,m].append(secs)
                trials.append(dict(launch=launch,engine=mode,round=rnd,input_tokens=length,batch=b,arm=names[m],
                    block=1+(j if native else j//2),position_in_pair=None if native else 1+j%2,grid=grid,output_tokens=b*64,
                    wall_seconds=secs,output_tok_per_second=x['tokens_s'],output_sha256=digest(ids)))
            if not native:
                for j in range(4):
                    x,y=t[2*j:2*j+2]
                    assert {x['mode'],y['mode']}=={3,4} and x['output_ids']==y['output_ids']
                    equal_tokens+=b*64
                    c,k=sorted([x,y],key=lambda v:v['mode'])
                    pairs.append(dict(round=rnd,input_tokens=length,batch=b,block=j+1,first=names[x['mode']],
                                 cached_s=c['wall_s'],compact_s=k['wall_s'],delta_pct=100*(c['wall_s']/k['wall_s']-1)))
    assert (checks,len(trials),len(pairs),equal_tokens)==(336,144,48,10240)
    print('EXP27 | 336 matched layer checks, 144 trials, 48 matched pairs, 10240 matching output positions')
    for i,(length,b) in enumerate(p['profiles']):
        g=summary['groups'][f'{length}x{b}']
        durations={m:[sum(times[i,r,m]) for r in range(1,5)] for m in names}
        for a,c,key in [(3,4,'compact_vs_cached'),(1,3,'cached_vs_native'),(1,4,'compact_vs_native')]:
            x,y=durations[a],durations[c];v=g[key]
            check(16*64*b/sum(x),v['baseline_tok_s']);check(16*64*b/sum(y),v['candidate_tok_s'])
            check(delta(x,y),v['delta_pct'])
            for j in range(4):check(100*(x[j]/y[j]-1),v['round_pct'][j])
            if a==3:
                rows=[u for u in pairs if u['input_tokens']==length]
                assert len(rows)==16 and sum(u['delta_pct']>0 for u in rows)==v['wins']
                for m in (3,4):
                    first=[u for u in rows if u['first']==names[m]]
                    assert len(first)==8
                    check(delta([u['cached_s'] for u in first],[u['compact_s'] for u in first]),v['by_first'][str(m)])
                loo=[delta(x[:j]+x[j+1:],y[:j]+y[j+1:]) for j in range(4)]
                print(length,'Compact vs Cached %',round(delta(x,y),6),'leave-one-round-out %',[round(d,6) for d in loo],'mean added ms',round(1000*(sum(y)-sum(x))/16,5))
                print('Round seconds',x,y,'wins',v['wins'],'median pair percentage',statistics.median(u['delta_pct'] for u in rows))
    for n in (24,25):
        s=read(n,'summary')
        for arm,items in s['named_buffers'].items():
            rows=items['logical_slots']+1
            assert items['kv_bytes']==rows*28*2*4*128*(2 if arm=='native' else 1)
            assert items['named_bytes']==sum(items[k] for k in ('kv_bytes','scale_bytes','work_bytes','scratch_bytes','output_bytes'))
            for rnd in range(1,5):
                pool=read(n,f'{arm}{rnd}_pool')
                assert pool['slots']==rows and pool['kv_bytes']==items['kv_bytes']
        for a,b,c,label in [(3,4,7,'3520x4'),(5,6,8,'7040x2')]:
            secs=defaultdict(list);refs={}
            for arm in ['native','wide']:
                for rnd in range(1,5):
                    r={q['index']:q for q in read(n,f'{arm}{rnd}_rows')}
                    idxs=[a,b]+([c] if c in r else [])
                    for i in idxs:
                        assert r[i]['prompt_hashes']==refs.setdefault(i,r[i]['prompt_hashes'])
                        assert len(r[i]['trials'])==2
                        secs[arm,i].extend(x['wall_s'] for x in r[i]['trials'])
            assert refs[a]+refs[b]==refs[c]==prompts[c-7]
            left=secs['native',a]+secs['native',b];right=secs['wide',c]
            if n==24:
                check(delta(left,right),s['capacity'][label]['native']['delta_pct'])
                print('EXP24',label,'capacity %',delta(left,right),'avg wall times',sum(left)/8,sum(right)/8)
            else:
                check(delta(secs['native',c],right),s['groups'][label]['packed']['delta_pct'])
                check(delta(left,secs['native',c]),s['groups'][label]['bf16_batch']['delta_pct'])
                print('EXP25',label,'same batch %',delta(secs['native',c],right),'BF16 batch %',delta(left,secs['native',c]),'cross %',delta(left,right))
    p=read(26,'plan');scores=Counter();seq=ans=0;rows=read(26,'rows')
    assert len(rows)==256 and len(set(p['excluded']))==288
    order=sorted(set(range(1319))-set(p['excluded']),key=lambda i:hashlib.sha256((p['salt']+str(i)).encode()).digest())
    assert [r['id'] for r in rows]==order[:256]
    for r in rows:
        u,v=[r['results'][name] for name in ('BF16','Cached')]
        for q in [u,v]:
            assert not q['hit_cap'] and q['token_ids'][-1]==q['finish']['matched']==151645
            pred=re.match(r'\s*\{\s*([\\$.,\d-]+)\s*\}',q['text'].split('\\boxed')[-1])[1].replace(',','').replace('$','').replace(chr(92),'')
            assert Decimal(pred)==Decimal(q['numeric_box'])
            assert (Decimal(pred)==Decimal(r['gold']))==q['correct']
        scores[int(u['correct']),int(v['correct'])]+=1
        seq+=u['token_ids']==v['token_ids'];ans+=Decimal(u['numeric_box'])==Decimal(v['numeric_box'])
    assert scores=={(1,1):230,(1,0):3,(0,1):3,(0,0):20} and seq==105 and ans==246
    # Exact enumeration of the empirical paired bootstrap via convolution.
    dist={0:1.}
    for _ in rows:
        b=Counter()
        for k,prob in dist.items():
            for (x,y),freq in scores.items():b[k+y-x]+=prob*freq/len(rows)
        dist=b
    def quantile(p):
        total=0
        for k in sorted(dist):
            total+=dist[k]
            if total>=p:return k*100/len(rows)
    print('EXP26',scores,'matching sequences',seq,'matching answers',ans,'exploratory paired bootstrap pp',quantile(.025),quantile(.975))
    return trials,pairs
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Python without -O required')
    for rows,name in zip(recompute(),['EXP27_trials.csv','EXP27_pairs.csv']):
        data=csv_bytes(rows)
        assert (directory('EXP27')/'data'/name).read_bytes()==data, name+' mismatch'
    print('All independent metrics and CSV checks passed.')
