"""EXP11: real paged INT8 KV storage with a BF16 SDPA reader."""
import argparse, datetime, fcntl, hashlib, json, math, os, random, sys
import subprocess, traceback, zipfile
from pathlib import Path

L = 28
POLICIES = {'BF16':[], 'TH_A':[], 'CH_A':list(range(L)), 'MIX_A':[0,27]}
PAGE=16
INSTRUCTION = r"Please reason step by step. End with the final answer in \boxed{number}. Put only one plain number inside the box, without units."
CAL_HASH = "9c14a4cd4517f752110f5c893aba2bc162d5b212c4eebb50e43647c8ac9b68c3"
def sha(b):
    return hashlib.sha256(b).hexdigest()
def load(p):
    return json.loads(p.read_text(encoding='utf-8'))
def write(p,obj):
    tmp=p.with_name(p.name+'.part')
    tmp.write_text(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(p)
def quant(x,step):
    import torch
    f=x.float()
    if step is None:step=f.abs().amax(dim=-1,keepdim=True).clamp_min(1.e-12)/127
    return (torch.round(f/step).clamp(-127,127).to(torch.int8).float()*step).to(x.dtype)

def cache_type(base,steps):
    class Probe(base):
        def __init__(self,policy):
            super().__init__()
            self.policy=policy
            self.calls=[0]*L
            self.static=[0]*L
        def update(self,key_states,value_states,layer_idx,cache_kwargs=None,**kwargs):
            i=layer_idx
            self.calls[i]+=1
            if self.policy!='BF16':
                ch=i in POLICIES[self.policy]
                self.static[i]+=int(ch)
                key_states=quant(key_states,steps['k'][i] if ch else None)
                value_states=quant(value_states,steps['v'][i] if ch else None)
            pair=super().update(key_states,value_states,i,cache_kwargs,**kwargs)
            return tuple(x.contiguous() for x in pair)
        def check(self,n):
            if self.calls!=[n]*L or self.static!=[n if i in POLICIES[self.policy] else 0 for i in range(L)]:
                raise RuntimeError('Unexpected cache update count or routing')
    return Probe

def scales(path,torch):
    # Layout and units verified by the uploaded EXP08 protocol.
    layers=torch.load(path,map_location='cpu',weights_only=True)['layers']
    steps={}
    for kv in 'kv':
        blocks=[]
        for i in range(L):
            rec=layers[str(i)] if isinstance(layers,dict) and str(i) in layers else layers[i]
            x=rec[kv+'_absmax'].float().squeeze()
            if tuple(x.shape)==(128,4):x=x.T
            if tuple(x.shape)!=(4,128) or not torch.isfinite(x).all() or (x<=0).any():
                raise ValueError(f'Invalid {kv} absmax at layer {i}')
            blocks.append(x)
        steps[kv]=(torch.stack(blocks).to('cuda')/127)[:,None,:,None,:]
    return steps

ROWS_HASH='791077e4cfd5de004769cc9ff6452e6ecb000c7fd6f6b358289d91cacebe50ad'
def inputs(src):
    base=src/'exp09_main_n128_b4'
    if (base/'rows.json').is_file():
        data=(base/'rows.json').read_bytes()
        meta=load(base/'protocol.json')
    else:
        p=next((p for p in (base/'exp09_results.zip',Path('EXP09_results.zip'),Path('exp09_results.zip')) if p.is_file()),None)
        if p is None:raise FileNotFoundError('Keep the original EXP09 folder or place EXP09_results.zip in the working directory.')
        with zipfile.ZipFile(p) as z:
            data=z.read('rows.json')
            meta=json.loads(z.read('protocol.json'))
    if sha(data)!=ROWS_HASH or meta['instruction']!=INSTRUCTION or meta['calibration_sha256']!=CAL_HASH:
        raise ValueError('EXP09 inputs differ from audited run')
    if sha((src/'scales_64.pt').read_bytes())!=CAL_HASH:raise ValueError('EXP05 scales SHA mismatch')
    return json.loads(data),meta

def main():
    import tempfile
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='exp05_7B_20261213_231302_ob7rlcec')
    p.add_argument('--model',default='models/Qwen2.5-7B-Instruct')
    p.add_argument('--quick',action='store_true',help='2 inputs, 8 decode steps each')
    p.add_argument('--check',action='store_true')
    p.add_argument('--status',action='store_true')
    p.add_argument('--foreground',action='store_true')
    p.add_argument('--worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    root=Path.cwd();src=Path(a.source).resolve();modeldir=Path(a.model).resolve()
    marker=root/'.exp11-latest'
    if a.status:
        if not marker.is_file():print('No run yet');return
        out=Path(marker.read_text().strip())
        print(out)
        f=out/'status.txt'
        status=f.read_text().strip() if f.exists() else 'STARTING'
        print(status)
        if status=='RUNNING':
            with open(root/'.exp11.lock','a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:print('Worker stopped before completion. See log.')
        if (out/'exp11.log').exists():print('\n'.join((out/'exp11.log').read_text(errors='replace').splitlines()[-18:]))
        return
    os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
    if not a.worker:
        lock=open(root/'.exp11.lock','a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('EXP11 already running. See --status.')
        rows,meta=inputs(src)
        if not (modeldir/'config.json').is_file():p.error('Model directory missing')
        print('EXP09 128 rows and EXP05 scales verified.')
        if a.check:
            print('SGLang metadata:',inspect_runtime()['version']);return
        out=Path(tempfile.mkdtemp(prefix='exp11_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'),dir=src))
        write(marker,str(out))
        if not a.foreground:
            log=out/'exp11.log'
            with log.open('w') as f:
                proc=subprocess.Popen([sys.executable,'-u',*sys.argv,'--worker',str(out)],start_new_session=True,
                  pass_fds=(lock.fileno(),),stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            print('Started PID',proc.pid,'\nOutput',out,'\ntail -f',log)
            return
    else:out=Path(a.worker)
    write(out/'status.txt','RUNNING\n')
    print('EXP11','quick' if a.quick else 'full','Output',out,flush=True)
    try:
        passed=run(a,src,out,modeldir)
        result=out/'exp11_results.zip'
        with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.suffix in ('.json','.txt') and f.name!='status.txt':z.write(f,f.name)
        with zipfile.ZipFile(result) as z:
            if z.testzip() is not None:raise RuntimeError('Bad archive')
    except BaseException:
        write(out/'status.txt','FAILED\n')
        traceback.print_exc();sys.exit(1)
    result_status='SUCCESS' if passed else 'REVIEW'
    write(out/'status.txt',result_status+'\n');print(result_status,result)

# Quantized K/V storage. Slot order is independent of logical token order.
def slot_order(capacity,seed):
    if capacity<=0 or capacity%PAGE:raise ValueError('capacity must be page aligned')
    pages=list(range(capacity//PAGE))
    random.Random(seed).shuffle(pages)
    if len(pages)>1 and pages==sorted(pages):pages.reverse()
    return [page*PAGE+j for page in pages for j in range(PAGE)]

class Pool:
    """INT8 [layer, K/V, physical slot, KV head, channel] with static scales."""
    def __init__(self,torch,steps,capacity):
        self.t=torch
        self.steps=steps
        self.capacity=capacity
        self.data=torch.empty((L,2,capacity,4,128),device='cuda',dtype=torch.int8)
    def store(self,layer,locations,key,value):
        # The allocator guarantees unique, in-range write locations.
        for axis,(name,tensor) in enumerate((('k',key),('v',value))):
            if tuple(tensor.shape)!=(locations.numel(),4,128):raise ValueError('Bad KV write shape')
            s=self.steps[name][layer,0,:,0,:]
            q=self.t.round(tensor.float()/s).clamp(-127,127).to(self.t.int8)
            self.data[layer,axis].index_copy_(0,locations,q)
    def read(self,layer,locations,dtype):
        out=[]
        for axis,name in enumerate(('k','v')):
            r=self.data[layer,axis].index_select(0,locations)
            scale=self.steps[name][layer,0,:,0,:]
            out.append((r.float()*scale).to(dtype))
        return tuple(out)

def paged_type(DynamicCache):
    class PagedCH(DynamicCache):
        def __init__(self,pool,slots):
            super().__init__()
            self.pool=pool
            self.slots=slots
            self.lengths=[0]*L
            self.calls=[0]*L
        def get_seq_length(self,layer_idx=0):
            return self.lengths[layer_idx]
        def get_mask_sizes(self,cache_position,layer_idx=0):
            return self.lengths[layer_idx]+int(cache_position.shape[0]),0
        def fetch(self,i,dtype):
            result=self.pool.read(i,self.slots[:self.lengths[i]],dtype)
            return tuple(x.transpose(0,1).unsqueeze(0).contiguous() for x in result)
        def update(self,key_states,value_states,layer_idx,cache_kwargs=None,**kwargs):
            i=layer_idx
            if key_states.shape[0]!=1 or key_states.shape!=value_states.shape:
                raise ValueError('Single sequence only')
            lo=self.lengths[i];hi=lo+key_states.shape[2]
            if hi>self.pool.capacity:raise OverflowError('KV pool too small')
            self.pool.store(i,self.slots[lo:hi],key_states[0].transpose(0,1),value_states[0].transpose(0,1))
            self.lengths[i]=hi;self.calls[i]+=1
            return self.fetch(i,key_states.dtype)
    return PagedCH

def inspect_runtime():
    # Read-only metadata inventory; no import, install, or changes to SGLang.
    import ast,importlib.metadata as md
    result={'version':None,'interfaces':{},'mode':'source signatures only, no server or backend loaded'}
    try:
        dist=md.distribution('sglang')
        result['version']=dist.version
    except md.PackageNotFoundError:dist=None
    roots=[Path('sglang/python/sglang'),Path('SGLang/python/sglang'),Path('int8-kv-cache/sglang/python/sglang')]
    if dist:roots.insert(0,Path(dist.locate_file('sglang')))
    for name in ('srt/mem_cache/memory_pool.py','srt/layers/attention/triton_backend.py'):
        for root in roots:
            path=root/name
            if not path.is_file():continue
            try:
                source=path.read_bytes()
                tree=ast.parse(source)
                api={}
                for cls in tree.body:
                    if isinstance(cls,ast.ClassDef):
                        for method in cls.body:
                            if isinstance(method,ast.FunctionDef) and method.name in ('get_key_buffer','get_value_buffer','set_kv_buffer','get_kv_buffer','forward_decode','forward_extend','_create_buffers'):
                                api[cls.name+'.'+method.name]=[arg.arg for arg in method.args.args+method.args.kwonlyargs]
                result['interfaces'][name]={'sha256':sha(source),'args':api}
            except Exception as e:result['interfaces'][name]={'error_type':type(e).__name__}
            break
    return result

def nbytes(x):return x.element_size()*x.numel()

def measure(torch,steps):
    import gc
    # Deltas contain only the single slab. Static scales and index tensors are reported separately.
    sb=sum(nbytes(x) for x in steps.values())
    if sb!=114688:raise ValueError('Unexpected scale size')
    table=[]
    for cap in (512,2048,8192):
        row={'slots':cap,'step_bytes':sb,'mapping_bytes':cap*8}
        for name,dtype in [('bf16',torch.bfloat16),('int8',torch.int8)]:
            gc.collect()
            torch.cuda.synchronize()
            before=torch.cuda.memory_allocated()
            slab=torch.empty((L,2,cap,4,128),device='cuda',dtype=dtype)
            slab.zero_()
            torch.cuda.synchronize()
            row[name+'_allocated_delta']=torch.cuda.memory_allocated()-before
            row[name+'_payload']=nbytes(slab)
            del slab
        if row['bf16_payload']!=2*row['int8_payload'] or row['int8_payload']!=cap*28672:raise ValueError('Storage accounting mismatch')
        row['saving_with_metadata']=1-(row['int8_payload']+sb+cap*8)/(row['bf16_payload']+cap*8)
        table.append(row)
        print('Pool bytes',row,flush=True)
    return table

def test_slots(torch,steps):
    # Independent physical slot oracle with mixed request order, shared prefix and suffix reuse.
    pool=Pool(torch,steps,96)
    perm=list(range(96));random.Random(7104).shuffle(perm)
    prefix=perm[:17];left=perm[17:36];right=perm[36:59]
    def idx(xs):return torch.tensor(xs,device='cuda',dtype=torch.long)
    checks=0
    for layer in range(L):
        expected={}
        def store(indices):
            x=torch.randn((len(indices),4,128),device='cuda',dtype=torch.bfloat16)
            y=torch.randn_like(x)
            pool.store(layer,idx(indices),x,y)
            # Independent reference is the EXP09 quantize and dequantize function.
            ref=[quant(v,steps[k][layer,0,:,0,:]) for k,v in (('k',x),('v',y))]
            expected.update({slot:(ref[0][j],ref[1][j]) for j,slot in enumerate(indices)})
        def check(indices):
            nonlocal checks
            got=pool.read(layer,idx(indices),torch.bfloat16)
            for axis in range(2):
                target=torch.stack([expected[slot][axis] for slot in indices])
                if not torch.equal(got[axis],target):raise ValueError(f'Slot mismatch at layer {layer}')
                checks+=1
        store(prefix);store(left);store(right)
        check(prefix+left);check(prefix+right)
        store(left[::-1])
        check(prefix+left[::-1]);check(prefix+right);check(prefix)
    return checks

def tensor_digest(x):
    import torch
    return sha(x.contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes())

def experiment(r,i,model,tok,torch,steps,base,count):
    import gc
    prompt=tok.apply_chat_template([{'role':'user','content':r['question']+'\n\n'+INSTRUCTION}],tokenize=True,add_generation_prompt=True)
    continuation=r['results']['BF16']['token_ids'][:count]
    if len(continuation)!=count:raise ValueError('Too few history tokens')
    total=len(prompt)+count
    capacity=math.ceil(total/PAGE)*PAGE
    ids=torch.tensor([prompt+continuation],device='cuda',dtype=torch.long)
    def trace(cache):
        scores=[]
        for j in range(count+1):
            tokens=ids[:,:len(prompt)] if j==0 else ids[:,len(prompt)+j-1:len(prompt)+j]
            x=model(input_ids=tokens,past_key_values=cache,use_cache=True,logits_to_keep=1,return_dict=True)
            scores.append(x.logits[0,-1].detach().clone())
            del x
        return torch.stack(scores).float().cpu()
    # Collect reference hashes, not a shadow BF16 cache in the INT8 run.
    ref=cache_type(base,steps)('CH_A')
    ref_scores=trace(ref)
    ref.check(count+1)
    digests=[]
    for layer in range(L):
        digests.append([tensor_digest(ref.layers[layer].keys),tensor_digest(ref.layers[layer].values)])
    del ref
    gc.collect()
    slots=slot_order(capacity,7104+i)
    if sorted(slots)!=list(range(capacity)):raise ValueError('Invalid page map')
    order=torch.tensor(slots,device='cuda',dtype=torch.long)
    pool=Pool(torch,steps,capacity)
    cur=paged_type(base)(pool,order)
    scores=trace(cur)
    if cur.lengths!=[total]*L or cur.calls!=[count+1]*L:raise RuntimeError('Cache not updated correctly')
    if len(cur.layers)!=0 or pool.data.dtype!=torch.int8:raise RuntimeError('Unexpected persistent cache state')
    wrong=[]
    for layer in range(L):
        for axis,t in enumerate(cur.fetch(layer,torch.bfloat16)):
            if tensor_digest(t)!=digests[layer][axis]:wrong.append([layer,axis])
    if not torch.isfinite(scores).all() or not torch.isfinite(ref_scores).all():raise ValueError('Non-finite scores')
    delta=(scores-ref_scores).abs().amax(-1)
    matches=scores.argmax(-1)==ref_scores.argmax(-1)
    return dict(id=r['id'],prompt_tokens=len(prompt),decode=count,slots=capacity,used=total,
        int8_payload=nbytes(pool.data),mapping_bytes=nbytes(order),page_order=[s//PAGE for s in slots[::PAGE]],
        kv_digest_mismatches=wrong,max_abs_logit_delta=delta.max().item(),per_position_max=delta.tolist(),
        prefill_match=bool(matches[0]),decode_matches=int(matches[1:].sum()),all_logits_equal=bool(torch.equal(scores,ref_scores)))

def run(a,src,out,modeldir):
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
    rows,meta=inputs(src)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
    torch.manual_seed(7104)
    steps=scales(src/'scales_64.pt',torch)
    rt=inspect_runtime();write(out/'sglang_info.json',rt)
    cases=rows[::8][:2 if a.quick else 16]
    count=8 if a.quick else 48
    write(out/'protocol.json',dict(experiment='EXP11',torch=torch.__version__,transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),mode='quick' if a.quick else 'full',model=str(modeldir),script=sha(Path(sys.argv[0]).read_bytes()),
        EXP09_rows_sha256=ROWS_HASH,scales_sha256=CAL_HASH,ids=[r['id'] for r in cases],decode=count,
        reference='EXP09 CH_A roundtrip into BF16 DynamicCache, contiguous SDPA input on both paths, single sequence on fixed BF16 histories',
        candidate='INT8 pool [28,2,slots,4,128], page size 16, static per-channel FP32 steps, gather to BF16 SDPA',
        note='Checks compare two CH_A storage paths. No SGLang backend execution, speed or total VRAM benchmark.'))
    with torch.inference_mode():
        mem=measure(torch,steps);write(out/'memory.json',mem)
        checks=test_slots(torch,steps);print('KV slot checks passed:',checks)
    tok=AutoTokenizer.from_pretrained(modeldir,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(modeldir,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    cfg=model.config
    if (cfg.model_type,cfg.num_hidden_layers,cfg.num_attention_heads,cfg.num_key_value_heads,cfg.hidden_size)!=('qwen2',28,28,4,3584):
        raise ValueError('Expected Qwen2.5-7B-Instruct')
    with torch.inference_mode():
        records=[]
        for i,r in enumerate(cases):
            val=experiment(r,i,model,tok,torch,steps,DynamicCache,count)
            records.append(val);write(out/'rows.json',records)
            print(f'{i+1}/{len(cases)} id={r["id"]} | KV mismatch {len(val["kv_digest_mismatches"])} | max logit delta {val["max_abs_logit_delta"]} | Top1 {val["decode_matches"]}/{count}',flush=True)
    info=dict(prompts=len(records),slot_checks=checks,decode_positions=count*len(records),decode_matches=sum(r['decode_matches'] for r in records),
              prefill_matches=sum(r['prefill_match'] for r in records),kv_digest_checks=2*L*len(records),
              kv_digest_mismatches=sum(len(r['kv_digest_mismatches']) for r in records),
              max_abs_logit_delta=max(r['max_abs_logit_delta'] for r in records),sglang_version=rt['version'])
    ok=info['kv_digest_mismatches']==0 and all(r['all_logits_equal'] for r in records)
    info['validation']='PASS' if ok else 'REVIEW'
    write(out/'summary.json',info)
    lines=['EXP11 | CH_A paged INT8 storage vs CH_A BF16 roundtrip reference']+[f'{k} = {v}' for k,v in info.items()]
    lines+=['Payload only (MiB). Savings include static steps and equal slot maps on both sides.']
    for r in mem:
        lines.append(f'{r["slots"]} slots: BF16 {r["bf16_payload"]/2**20:.2f} MiB, INT8 {r["int8_payload"]/2**20:.2f} MiB; incl. metadata saved {r["saving_with_metadata"]:.3%}')
    lines.append('No end-to-end throughput, total process memory or SGLang serving claim.')
    txt='\n'.join(lines)+'\n';print(txt);write(out/'summary.txt',txt)
    return ok

if __name__=='__main__':main()
