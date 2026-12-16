import os,sys,json,inspect,hashlib,importlib.metadata as md,subprocess
from pathlib import Path
out=Path(os.environ['EXP12_OUT'])
files=['sglang','torch','triton','sgl-kernel','flashinfer-python','transformers','numpy','torchvision','torchaudio']
meta=dict(python=sys.version.split()[0],versions={})
def save():(out/'environment.json').write_text(json.dumps(meta,indent=2))
for name in files:
    try:meta['versions'][name]=md.version(name)
    except md.PackageNotFoundError:meta['versions'][name]=None
save()
import torch
meta.update(torch_runtime=torch.version.cuda,device=torch.cuda.get_device_name(0),capability=torch.cuda.get_device_capability(0),
            free_gpu_mib=torch.cuda.mem_get_info()[0]//2**20)
save()
if meta['torch_runtime']!='12.8' or not torch.cuda.is_bf16_supported():raise RuntimeError('Expected CUDA 12.8 PyTorch with BF16')
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool as pool
meta['methods']={name:str(inspect.signature(getattr(pool,name))) for name in ['__init__','get_key_buffer','get_value_buffer','set_kv_buffer','get_kv_buffer']}
meta['pool_source_sha256']=hashlib.sha256(Path(inspect.getfile(pool)).read_bytes()).hexdigest()
save()
print('Runtime verified',meta,flush=True)
