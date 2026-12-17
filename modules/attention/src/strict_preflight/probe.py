import torch,json,hashlib,os,inspect,importlib.metadata as md
from pathlib import Path
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
out=Path(os.environ['EXP17_OUT'])
plan=json.loads((out/'plan.json').read_text())
if not torch.cuda.is_bf16_supported():
    raise RuntimeError('BF16 support required')
if (torch.version.cuda != '12.8' or md.version('sglang') != '0.5.4.post3'
        or md.version('torch').split('+')[0] != '2.8.0' or md.version('triton') != '3.4.0'):
    raise RuntimeError('Unsupported dependency. See docs/reproduce.md')
import kv_ops
from bench import load_steps
report=kv_ops.selftest(load_steps(torch,torch.device('cuda:0')))
(out/'kernel_test.json').write_text(json.dumps(report,indent=2))
print('Triton vs Torch self-test passed',report,flush=True)

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
fn=TritonAttnBackend.forward_decode
checks=kv_ops.test_pair(load_steps(torch,torch.device('cuda:0')))
(out/'pair_test.json').write_text(json.dumps(checks,indent=2))
print('K/V paired and indexed kernels verified',flush=True)
if not callable(fn):raise RuntimeError('Missing forward_decode')
import fusion
tests=fusion.tests()
(out/'attention_checks.json').write_text(json.dumps(tests,indent=2))
if any(not x['identical'] or x['fused']['relative_l2']>plan['oracle_limit'] for x in tests):
    raise RuntimeError('GPU attention preflight failed. Inspect attention_checks.json.')
for method in ('get_key_buffer','get_value_buffer','set_kv_buffer','get_kv_buffer'):
    if not callable(getattr(MHATokenToKVPool,method,None)):
        raise RuntimeError('Unsupported cache interface: '+method)
