"""Local paired evaluation on a fixed, disjoint subset of GSM8K."""
import json,hashlib,re,math
from decimal import Decimal
from pathlib import Path

def choose(path,p):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=p['data_sha256']:
        raise ValueError('Expected original GSM8K test.jsonl from EXP09. Use --data to select it.')
    src=[json.loads(s) for s in raw.decode().splitlines() if s.strip()]
    if len(src)!=1319:raise ValueError('Incorrect row count')
    norm=lambda q:' '.join(q.split()).casefold()
    used=set(p['excluded'])
    seen={norm(src[i]['question']) for i in used}
    candidates=[]
    for i,x in enumerate(src):
        q=x['question'].strip()
        if i in used or norm(q) in seen:continue
        seen.add(norm(q))
        gold=x['answer'].rsplit('####',1)[-1].strip().replace(',','')
        if not q or not Decimal(gold).is_finite():raise ValueError('Invalid data')
        candidates.append(dict(id=i,question=q,gold=gold))
    rows=sorted(candidates,key=lambda x:hashlib.sha256((p['salt']+str(x['id'])).encode()).digest())[:p['n']]
    if len(rows)!=p['n']:raise ValueError('Selection too small')
    return rows

def boxed(text):
    matches=list(re.finditer(r'\\boxed\s*\{',text))
    if not matches:return None
    start=matches[-1].end()
    depth=1
    for i in range(start,len(text)):
        depth+=(text[i]=='{')-(text[i]=='}')
        if depth==0:
            s=text[start:i].strip().replace('−','-')
            s=re.sub(r'\\(?:text|mathrm)\{[A-Za-z $%/²³.\\]*\}\s*$','',s)
            s=s.replace(r'\,','').replace(r'\!','').strip()
            m=re.fullmatch(r'(?:\\?\$\s*)?([+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+))\s*(?:\\?%)?',s)
            if not m:return None
            return m[1].replace(',','')
    return None

def scored(text,gold,tokens,stop):
    pred=boxed(text)
    return dict(text=text,token_ids=tokens,tokens=len(tokens),hit_cap=not stop,
                numeric_box=pred,correct=bool(stop and pred is not None and Decimal(pred)==Decimal(gold)))

def normalize(reply,eos,cap):
    ids=list(reply['output_ids'])
    meta=reply.get('meta_info',{})
    fin=meta.get('finish_reason') or {}
    why=fin.get('type') if isinstance(fin,dict) else fin
    how=fin.get('matched') if isinstance(fin,dict) else None
    if why not in ('stop','length',None):raise ValueError('Unexpected termination '+str(fin))
    if not all(type(x)==int and x>=0 for x in ids):raise ValueError('Invalid token ID')
    hit=next((j for j,v in enumerate(ids) if v in eos),None)
    if hit is not None:
        if hit!=len(ids)-1:raise ValueError('Unexpected tokens after EOS')
    elif why=='stop' and isinstance(how,int) and how in eos and len(ids)<cap:
        ids.append(how)
    elif len(ids)!=cap or why=='stop':
        raise ValueError(f'Unrecognized stop. length={len(ids)}, finish={fin}')
    if not 1<=len(ids)<=cap:raise ValueError('Generated length outside cap')
    if meta.get('completion_tokens') not in (None,len(ids),len(reply['output_ids'])):raise ValueError('Completion length mismatch')
    return ids,ids[-1] in eos,fin

def paired(rows,ref,cand):
    only=lambda a,b:[v['id'] for v in rows if v['results'][a]['correct'] and not v['results'][b]['correct']]
    lost=only(ref,cand);won=only(cand,ref)
    d=len(lost)+len(won)
    pv=min(1.,2*sum(math.comb(d,i) for i in range(min(len(lost),len(won))+1))/2**d)
    changes=[];answer_changes=[]
    for row in rows:
        u,v=[row['results'][k] for k in [ref,cand]]
        if u['token_ids']!=v['token_ids']:
            pos=next((i for i,(a,b) in enumerate(zip(u['token_ids'],v['token_ids']),1) if a!=b),1+min(u['tokens'],v['tokens']))
            changes.append(dict(id=row['id'],first=pos))
        def numeric(x):return Decimal(x['numeric_box']) if x['numeric_box'] is not None else None
        if numeric(u)!=numeric(v):answer_changes.append(row['id'])
    return dict(ref=ref,candidate=cand,delta_pp=100*(len(won)-len(lost))/len(rows),ref_only=lost,candidate_only=won,
                p_exact=pv,different_sequences=changes,box_value_changes=answer_changes)

def schedule(i):
    return [[0,1,2],[2,1,0],[1,2,0],[0,2,1],[2,0,1],[1,0,2]][i%6]

def expected(prompt_lengths,outputs):
    return (max(len(v) for v in outputs)-1,
            sum((len(v)-1)*(2*l+len(v))//2 for l,v in zip(prompt_lengths,outputs,strict=True)))
