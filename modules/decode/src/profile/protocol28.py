"""Frozen sweep. First two rows reproduce EXP27. Last three rows are B1 retrieval."""
import json,hashlib,random,re,math
from statistics import mean,median
import dispatch

CASES=[(3520,4,64),(7040,2,64),(512,1,512),(512,4,512),(1920,1,512),(1920,4,512),
       (3072,1,512),(3072,4,512),(6656,1,512),(6656,2,512)]
DEPTHS=[10,30,50,70,90]
LENGTHS=[512,4096,8064]
def digest(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()

def protocol(p,quick):
    perf=[(l,b,8 if quick else n) for l,b,n in CASES]
    jobs=perf+[(l,1,24) for l in LENGTHS]
    grids=[dispatch.partitions(l,b,n,14848) for l,b,n in jobs]
    return dict(p,quick=quick,profiles=[[l,b] for l,b,n in jobs],sizes=[n for l,b,n in jobs],
                parts=grids,order=['native1','wide1'] if quick else ['native1','wide1','wide2','native2','wide3','native3','native4','wide4'],
                perf_indices=[0,1,7] if quick else list(range(10)),depths=[50] if quick else DEPTHS,
                copies=1 if quick else 10,primary=7,tag='EXP28',slots=14848,
                metric='Mean CUDA stream interval between successive ModelRunner forward ends after prefill. B4 3072 + 512.',
                paired='Cached INT8 relative to native BF16. Lower latency is better. Paired by launch round.',
                retrieval='B1, seeded English synthetic records, 8 digit code, exact CODE=########, first EOS cutoff, no sampling.',
                instrumentation='separate runs: plain, streaming TTFT, forward events, attention diagnostics, optional profilers')

def spec(p,i):
    return (*p['profiles'][i],p['sizes'][i])

def make_ids(seed,length):
    mid=seed[12:-12]
    if not mid:raise ValueError('Seed too short')
    return seed[:12]+(mid*(1+length//len(mid)))[:length-24]+seed[-12:]

def perf_inputs(p,i):
    length,b,_=spec(p,i)
    return [make_ids(q,length) for q in p['seeds'][:b]]

def selection(p):
    # Pre-register all cases before either engine starts.
    return [(i,d,j) for i in range(10,13) for d in p['depths'] for j in range(p['copies'])]

def needle(tok,p,i,depth,j):
    l,_,_=spec(p,i)
    seed=2807104+100000*i+100*depth+j
    rng=random.Random(seed)
    key='R'+str(rng.randrange(100000,999999))
    code=str(rng.randrange(10000000,100000000))
    def enc(s):return list(tok.encode(s,add_special_tokens=False))
    mark='<<INSERT_LEDGER_28>>'
    query=('Read the archive below. Each record has its own account ID and access code. '
           'Find the exact ID asked for at the end. Never use codes from other accounts.\n'
           'BEGIN ARCHIVE\n'+mark+'\nEND ARCHIVE\nWhat is the access code for account '+key+
           '? Respond only with CODE= followed by its 8 digits. Do not explain.')
    chat=tok.apply_chat_template([dict(role='user',content=query)],tokenize=False,add_generation_prompt=True)
    left,right=chat.split(mark)
    pre,post=enc(left),enc(right)
    target=enc('Account '+key+' has access code '+code+'.\n')
    avail=l-len(pre)-len(post)-len(target)
    if avail<150:raise ValueError('Not enough space in chat template')
    cut=round(avail*depth/100)
    records=[];used={key};values={code}
    topics=['copper','orchard','cedar','coral','quartz','harbor','birch','atlas','timber','pearl','prairie','river']
    while len(records)<l//13+15:
        k='R'+str(rng.randrange(100000,999999));v=str(rng.randrange(10000000,100000000))
        if k in used or v in values:continue
        used.add(k);values.add(v)
        records.append('Account '+k+' has access code '+v+'.')
        if len(used)>6 and rng.random()<.45:
            records.append('The '+rng.choice(topics)+' office reviewed the '+rng.choice(topics)+' file during the '+rng.choice(['winter','spring','summer','autumn'])+' audit.')
    # Keep complete distractor records. Short end padding never bisects a key or code.
    lines=iter(records)
    pad=enc(' ')[0]
    def fill(budget,front=False):
        part=[]
        while len(part)<budget:
            v=enc(next(lines)+'\n')
            if len(v)+len(part)>budget:break
            part.extend(v)
        spaces=[pad]*(budget-len(part))
        return spaces+part if front else part+spaces
    ids=pre+fill(cut,True)+target+fill(avail-cut)+post
    rendered=tok.decode(ids,skip_special_tokens=False)
    if len(ids)!=l or rendered.count(key)!=2 or rendered.count(code)!=1 or ('Account '+key+' has access code '+code+'.') not in rendered:
        raise RuntimeError('Ambiguous retrieval prompt or bad length')
    case=dict(id=f'{l}-{depth}-{j}',seed=seed,length=l,depth=depth,rep=j,account=key,gold=code,
              start_0based=len(pre)+cut,prompt_sha256=digest(ids),other_records=rendered.count(' has access code ')-1)
    if case['other_records']<2:raise ValueError('Missing distractors')
    return ids,case

def score(text,gold):
    strict=text.strip()=='CODE='+gold
    digits=re.findall(r'(?<!\d)\d{8}(?!\d)',text)
    return dict(exact=strict,unique_code_correct=digits==[gold],pred=digits[0] if len(digits)==1 else None,
                format_ok=bool(re.fullmatch(r'CODE=\d{8}',text.strip())))
def paired(rows,k):
    ref=[x['native'][k] for x in rows];test=[x['wide'][k] for x in rows]
    lost=sum(a and not b for a,b in zip(ref,test));gained=sum(b and not a for a,b in zip(ref,test))
    n=lost+gained
    pv=min(1.,2*sum(math.comb(n,i) for i in range(min(lost,gained)+1))/2**n)
    return dict(n=len(rows),BF16=sum(ref),Cached=sum(test),BF16_only=lost,Cached_only=gained,
                delta_pp=100*(gained-lost)/len(rows),mcnemar_p=pv)

def schedule(l,b,n,ns):
    return [n-1,b*sum(range(l+1,l+n)),sum(min(ns,((l+x)*b+63)//64) for x in range(1,n))]

def trace_stats(trace,n,b,tag,path):
    pairs=trace['forward_ms']
    if len(pairs)!=n or trace['mode']!=path or trace['tag']!=tag:raise RuntimeError('Trace alignment')
    prev=0.;dur=[];gaps=[]
    for j,(x,y) in enumerate(pairs):
        if not (math.isfinite(y) and math.isfinite(x) and 0<=x<y and x>=prev-.01):raise RuntimeError('CUDA clock')
        if j:gaps.append(x-prev)
        dur.append(y-x);prev=y
    end_interval=(pairs[-1][1]-pairs[0][1])/(n-1)
    out=dict(prefill_forward_ms=dur[0],forward_decode_ms=mean(dur[1:]),inter_forward_ms=mean(gaps),
             tpot_ms=end_interval,decode_window_ms=end_interval*(n-1),decode_tok_s=b*1000/end_interval,
             step_p50_ms=median(dur[1:]),step_p95_ms=sorted(dur[1:])[math.ceil(.95*(n-1))-1])
    detail=trace['detail_us']
    if tag==1 and detail:raise RuntimeError('Layer probes in forward timing')
    if tag==2:
        expected={'attention_with_write','write'}
        if path==2:expected|={'restore','staged_core'}
        if path==3:expected.add('cached_core')
        vals={}
        for step,layer,name,x in detail:
            key=(step,layer,name)
            if key in vals or not 0<=x<math.inf:raise RuntimeError('Invalid event')
            vals[key]=x
        if set(vals)!={(s,l,m) for s in range(1,n) for l in range(28) for m in expected}:
            raise RuntimeError('Incomplete per-layer trace')
        out['us_per_layer']={m:mean(vals[s,l,m] for s in range(2,n) for l in range(28)) for m in sorted(expected)}
        # Inclusive time less nested write includes backend and instrumentation overhead.
        v=out['us_per_layer'];v['attention_ex_write_us']=v['attention_with_write']-v['write']
    return out
