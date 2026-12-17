import torch,json,hashlib,os,inspect,importlib.metadata as md
from pathlib import Path
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
out=Path(os.environ['EXP13_OUT'])
plan=json.loads((out/'plan.json').read_text())
if not torch.cuda.is_bf16_supported():
    raise RuntimeError('BF16 support required')
if (torch.version.cuda != '12.8' or md.version('sglang') != '0.5.4.post3'
        or md.version('torch').split('+')[0] != '2.8.0' or md.version('triton') != '3.4.0'):
    raise RuntimeError('Unsupported dependency. See docs/reproduce.md')

for method in ('get_key_buffer','get_value_buffer','set_kv_buffer','get_kv_buffer'):
    if not callable(getattr(MHATokenToKVPool,method,None)):
        raise RuntimeError('Unsupported cache interface: '+method)
