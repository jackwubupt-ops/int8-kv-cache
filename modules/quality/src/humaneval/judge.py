import sys,os,zipfile,subprocess,signal,tempfile,json,math,re,gzip,hashlib,itertools
from collections import Counter
from pathlib import Path
from kv import POLICIES,CAP
HASH='b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef'
def resource(name):
    if Path(sys.argv[0]).suffix=='.zip':
        with zipfile.ZipFile(sys.argv[0]) as z:return z.read(name)
    return Path(__file__).with_name(name).read_bytes()
BOOT=resource('jail.py').decode()
def problems():
    dat=resource('HumanEval.jsonl.gz')
    if hashlib.sha256(dat).hexdigest()!=HASH:raise ValueError('Bad dataset')
    rows=list(map(json.loads,gzip.decompress(dat).splitlines()))
    if [r['task_id'] for r in rows]!=['HumanEval/'+str(i) for i in range(164)]:raise ValueError('Task IDs')
    return rows
def extract(raw):
    match=re.search(r'(?im)^[ \t]*`{3}(?:python3?|py)?[ \t]*\r?\n',raw)
    if not match:return raw.strip('\r\n'),'plain'
    parts=re.split(r'(?m)^[ \t]*`{3}[ \t]*\r?$',raw[match.end():],maxsplit=1)
    return parts[0].strip('\r\n'),'fenced' if len(parts)==2 else 'unclosed'
def trial(p,code,reference=False,wall=5):
    payload={k:p[k] for k in ('entry_point','test','prompt')}
    payload.update(code=code,reference=reference)
    with tempfile.TemporaryDirectory() as wd:
        proc=subprocess.Popen([sys.executable,'-I','-S','-B','-c',BOOT],stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,close_fds=True,
            start_new_session=True,cwd=wd,env={'LC_ALL':'C.UTF-8','TZ':'UTC'})
        try:proc.communicate(json.dumps(payload).encode(),timeout=wall)
        except subprocess.TimeoutExpired:
            proc.kill();proc.wait()
            return 'timeout'
    rc=proc.returncode
    status={20:'pass',21:'assertion',22:'syntax',23:'restricted_import_or_access',24:'missing_function',
            25:'memory',26:'exception',-signal.SIGKILL:'timeout_or_kill',-signal.SIGXCPU:'timeout',
            -signal.SIGSEGV:'crash',-signal.SIGABRT:'crash'}.get(rc)
    if status is None:raise RuntimeError(f'Judge bootstrap/child failed (exit={rc}), scoring stopped')
    return status
def health():
    p=dict(prompt='def f(x):\n    pass\n',entry_point='f',test='def check(c):\n    assert c(4)==5\n')
    cases={'return x+1':'pass','return x':'assertion','return (':'syntax','import os':'restricted_import_or_access',
           'raise SystemExit(0)':'exception','while True: pass':'timeout'}
    for src,want in cases.items():
        got=trial(p,'def f(x):\n    '+src,wall=0.6 if want=='timeout' else 5)
        if got!=want:raise RuntimeError(f'Judge health check expected {want}, got {got}')
    return True
def canonical(tasks):
    bad={}
    for p in tasks:
        status=trial(p,p['canonical_solution'],True)
        if status!='pass':bad[p['task_id']]=status
    if bad:raise RuntimeError('Reference check failed '+str(bad))
    return len(tasks)
def paired(scored):
    ids=list(scored)
    n=len(ids)
    result={}
    for a,b in itertools.combinations(POLICIES,2):
        def only(x,y):return [k for k in ids if scored[k][x]['passed'] and not scored[k][y]['passed']]
        left,right=only(a,b),only(b,a)
        m=len(left)+len(right)
        p=min(1.,2*sum(math.comb(m,i) for i in range(min(len(left),len(right))+1))/(2**m))
        result[b+' minus '+a]=dict(delta_pp=100*(len(right)-len(left))/n,left_only=left,right_only=right,exact_mcnemar_p=p)
    return result
