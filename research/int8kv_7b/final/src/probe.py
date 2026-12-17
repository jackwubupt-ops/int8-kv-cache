import torch,json,hashlib,os,inspect,importlib.metadata as md
from pathlib import Path
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
out=Path(os.environ['EXP28_OUT'])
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
import fusion
import exp28_policy as policy
tests=fusion.tests(plan)
(out/'attention_checks.json').write_text(json.dumps(tests,indent=2))
problems=[dict(lengths=x['lengths'],reasons=policy.assess(x,plan)) for x in tests if policy.assess(x,plan)]
if problems:
    (out/'guard_failures.json').write_text(json.dumps(problems,indent=2))
    raise RuntimeError('EXP28 GPU attention guard failed: '+str(problems))
r=policy.report_checks(tests,plan)
print('Numerical gate passed.',r,'Nonexact within tolerance' if r['nonexact'] else 'Exact',flush=True)


from sglang.srt.model_executor.model_runner import ModelRunner
(out/'interface.json').write_text(json.dumps(dict(model_forward=str(inspect.signature(ModelRunner.forward)),
    model_runner_sha256=hashlib.sha256(Path(inspect.getfile(ModelRunner)).read_bytes()).hexdigest())))
# Lock retrieval tokenization before launching either model.
from transformers import AutoTokenizer
import protocol28
tok=AutoTokenizer.from_pretrained(os.environ['EXP28_MODEL'],local_files_only=True,trust_remote_code=False)
manifest=[protocol28.needle(tok,plan,*x)[1] for x in protocol28.selection(plan)]
(out/'retrieval_plan.json').write_text(json.dumps(manifest,indent=2))
print('Validated all synthetic prompts',len(manifest),flush=True)
