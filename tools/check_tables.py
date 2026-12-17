"""Recompute key claims from the released timing and score tables. No inference."""
from pathlib import Path
import csv
import hashlib
from statistics import mean

root = Path(__file__).resolve().parents[1]

def read(name, n):
    paths = list(root.glob('modules/*/data/' + name + '.csv'))
    assert len(paths) == 1
    with paths[0].open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n, name
    return rows

def delta(a,b):
    return round(100*(a/b-1),2)

def rate(rows, tokens='tokens', sec='seconds'):
    return sum(int(r[tokens]) for r in rows)/sum(float(r[sec]) for r in rows)

def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        h,p = line.split('  ',1)
        assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
    batch = read('batching',80)
    for exp,expect in [('24',[42.25,40.51]),('25',[-1.87,-0.42])]:
        for length,want in zip(['3520','7040'],expect):
            rows=[r for r in batch if r['exp']==exp and r['length']==length]
            a,b=[rate([r for r in rows if r['arm']==arm]) for arm in ['native','wide']]
            assert delta(b,a)==want
            print('EXP'+exp,length,'throughput %',delta(b,a))
    g=read('gsm8k',256)
    assert len({r['id'] for r in g})==256
    assert [sum(int(r[k+'_correct']) for r in g) for k in ('bf16','int8')]==[233,233]
    assert sum(r['bf16_correct']!=r['int8_correct'] for r in g)==6
    comp=read('compact',144)
    a,b=[rate([r for r in comp if r['arm']==arm and r['input_tokens']=='3520'],'output_tokens','wall_seconds') for arm in ['Cached','Compact']]
    assert delta(b,a)==-0.19
    with (root/'modules/decode/raw/EXP23_trials.csv').open() as f:
        sweep=list(csv.DictReader(f))
    assert len(sweep)==160
    for length,b,expected in [(1920,1,1.068),(1920,4,-1.151),(3968,1,1.189),(3968,2,-0.174),(8064,1,1.153)]:
        group=[r for r in sweep if int(r['length'])==length and int(r['batch'])==b]
        def speed(arm):
            rows=[r for r in group if r['arm']==arm]
            assert {int(r['round']) for r in rows}=={1,2,3,4}
            return rate(rows,'output_tokens','wall_s')
        assert round(100*(speed('Cached')/speed('BF16')-1),3)==expected
        assert speed('Fused')>0
    print('Length sweep verified from 160 individual timings.')
    trials=read('EXP28_trials',80)
    for shape in dict.fromkeys(r['shape'] for r in trials):
        a,b=[[r for r in trials if r['shape']==shape and r['arm']==arm] for arm in ['BF16','Cached']]
        for rows in (a,b):
            assert sorted(r['round'] for r in rows)==list('1234')
        t=delta(mean(float(r['tpot_ms']) for r in b),mean(float(r['tpot_ms']) for r in a))
        w=delta(sum(float(r['wall_ms']) for r in a),sum(float(r['wall_ms']) for r in b))
        print('EXP28',shape,'TPOT %',t,'throughput %',w)
        if shape=='3072x4':
            assert (t,w)==(2.66,-3.18)
    a=read('EXP28_attention',120)
    for shape in {r['shape'] for r in a}:
        staged,cached=[mean(float(r['attention_with_write_us']) for r in a if r['shape']==shape and r['path']==arm) for arm in ('staged','cached')]
        assert cached<staged
    assert all(int(r['calls'])==28 for r in read('EXP28_kernels',18))
    rr=read('EXP28_retrieval',150)
    assert len({r['case_id'] for r in rr})==150
    for l,want in [('512',[50,50]),('4096',[48,48]),('8064',[50,42])]:
        vals=[sum(int(r[k]) for r in rr if r['length']==l) for k in ('BF16','Cached')]
        assert vals==want
        print('Retrieval',l,vals)
    he=read('HumanEval_scores',164)
    assert len({r['task_id'] for r in he})==164
    assert [sum(r[k]=='pass' for r in he) for k in ['BF16','TH_A','CH_A']]==[133,134,132]
    print('Verified GSM8K 233 of 256 in each arm, HumanEval 133/134/132 out of 164 each.')

if __name__=='__main__':
    main()
