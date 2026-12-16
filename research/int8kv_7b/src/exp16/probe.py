import torch,json,hashlib,os,inspect,importlib.metadata as md
from pathlib import Path
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
out=Path(os.environ['EXP16_OUT'])
plan=json.loads((out/'plan.json').read_text())
versions={name:md.version(name) for name in plan['versions']}
h=hashlib.sha256(Path(inspect.getfile(MHATokenToKVPool)).read_bytes()).hexdigest()
info={'versions':versions,'pool_hash':h,'gpu':torch.cuda.get_device_name(0),'free_mib':torch.cuda.mem_get_info(0)[0]//2**20,
      'cuda':torch.version.cuda}
(out/'environment.json').write_text(json.dumps(info,indent=2))
print('Environment',info,flush=True)
if h!=plan['pool_sha256'] or versions!=plan['versions']:raise RuntimeError('Runtime drift from EXP12. Inspect environment.json.')
if info['cuda']!='12.8' or not torch.cuda.is_bf16_supported():raise RuntimeError('Expected BF16 GPU, CUDA 12.8')
import kv_ops
from bench import load_steps
report=kv_ops.selftest(load_steps(torch,torch.device('cuda:0')))
(out/'kernel_test.json').write_text(json.dumps(report,indent=2))
print('Triton vs Torch self-test passed',report,flush=True)

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
fn=TritonAttnBackend.forward_decode
src=inspect.getsource(fn)
(out/'decode_interface.json').write_text(json.dumps(dict(signature=str(inspect.signature(fn)),source_hash=hashlib.sha256(src.encode()).hexdigest(),
    metadata_lines=[x.strip() for x in src.splitlines() if any(token in x for token in ['metadata','kv_indices','kv_indptr','get_kv_buffer'])]),indent=2))
checks=kv_ops.test_pair(load_steps(torch,torch.device('cuda:0')))
(out/'pair_test.json').write_text(json.dumps(checks,indent=2))
print('K/V paired and indexed kernels verified',flush=True)
if hashlib.sha256(src.encode()).hexdigest()!=plan['decode_hash']:
    raise RuntimeError('Unexpected forward_decode implementation. Compare decode_interface.json against EXP15.')
# Synthetic, repeated work on ONE layer. CUDA event intervals include possible host launch gaps.
import statistics
def micro():
    device=torch.device('cuda:0')
    steps=load_steps(torch,device)
    ks,vs=steps['k'][0].contiguous(),steps['v'][0].contiguous()
    k,v=[torch.randint(-127,128,(8193,4,128),device=device,dtype=torch.int32).to(torch.int8) for _ in range(2)]
    dst=tuple(torch.empty_like(k,dtype=torch.bfloat16) for _ in range(2))
    def call(positions,indexed):
        return kv_ops.read_pair(k,v,ks,vs,positions,indexed,dst)
    rows=[]
    for n in (129,764,1025,4348):
        indices=[torch.arange(1,n+1,device=device,dtype=torch.int64),torch.randperm(8192,device=device)[:n]+1]
        cases=[('full',indices[0],False),('contiguous',indices[0],True),('scattered',indices[1],True)]
        for name,pos,indexed in cases:
            for d in dst:d.fill_(float('nan'))
            call(pos,indexed)
            use=pos if indexed else torch.arange(8193,device=device)
            for buf,d,s in zip((k,v),dst,(ks,vs)):
                ref=(buf.index_select(0,use).float()*s).bfloat16()
                if not torch.equal(d.index_select(0,use),ref):raise RuntimeError('Micro read mismatch')
            for _ in range(10):call(pos,indexed)
        torch.cuda.synchronize()
        data={name:[] for name,_,_ in cases}
        for rep in range(6):
            seq=cases[rep%3:]+cases[:rep%3]
            if rep>=3:seq=seq[::-1]
            for name,pos,indexed in seq:
                start=torch.cuda.Event(enable_timing=True)
                end=torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(100):call(pos,indexed)
                end.record()
                end.synchronize()
                data[name].append(start.elapsed_time(end)*10)
        rows.append(dict(n=n,us=data,median_us={k:statistics.median(v) for k,v in data.items()}))
        print('Micro',n,rows[-1]['median_us'],'us',flush=True)
    return rows
(out/'micro.json').write_text(json.dumps(micro(),indent=2))
