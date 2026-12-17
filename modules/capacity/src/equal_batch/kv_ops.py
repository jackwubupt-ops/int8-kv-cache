"""EXP25. Qwen KV tensors only. 4 heads x 128 channels per token. No changes to attention."""
import triton
import triton.language as tl
import torch

@triton.jit
def _round(x, step):
    # Match torch.round on FP32 quotients, including negative half-integers.
    v = tl.maximum(-127.0, tl.minimum(127.0, tl.div_rn(x.to(tl.float32), step)))
    f = tl.floor(v)
    i = f.to(tl.int32)
    r = v - f
    inc = (r > 0.5) | ((r == 0.5) & ((i & 1) != 0))
    return (i + inc.to(tl.int32)).to(tl.int8)

@triton.jit
def _write(K, V, KS, VS, POS, KD, VD, SK, SV, SLOTS:tl.constexpr, BLOCK:tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)*BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(POS + row).to(tl.int32)
    dest = slot*512 + col
    qk = _round(tl.load(K + row*SK + col), tl.load(KS + col))
    qv = _round(tl.load(V + row*SV + col), tl.load(VS + col))
    tl.store(KD + dest, qk, mask=(slot >= 0) & (slot < SLOTS))
    tl.store(VD + dest, qv, mask=(slot >= 0) & (slot < SLOTS))

@triton.jit
def _read(SRC, STEP, DST, N:tl.constexpr, BLOCK:tl.constexpr):
    col = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    v = tl.load(SRC+col, mask=col<N, other=0).to(tl.float32)
    s = tl.load(STEP+col%512)
    tl.store(DST+col, (v*s).to(tl.bfloat16), mask=col<N)

def store(k,v,ks,vs,loc,kd,vd):
    n=loc.numel()
    if not n:return
    k=k.reshape(n,512)
    v=v.reshape(n,512)
    if k.stride(1)!=1:k=k.contiguous()
    if v.stride(1)!=1:v=v.contiguous()
    loc=loc.reshape(-1).contiguous()
    if loc.dtype not in (torch.int32,torch.int64) or loc.device!=kd.device:
        raise ValueError('Expected CUDA slot indices')
    # Slot ownership and bounds are supplied by the SGLang allocator.
    _write[(n,4)](k,v,ks,vs,loc,kd,vd,k.stride(0),v.stride(0),kd.shape[0],128,num_warps=2)

def read(src,step):
    dst=torch.empty_like(src,dtype=torch.bfloat16)
    size=src.numel()
    _read[(triton.cdiv(size,1024),)](src,step,dst,size,1024,num_warps=4)
    return dst

def selftest(steps):
    device=steps['k'].device
    torch.manual_seed(7104)
    checks=[]
    for case,n,slots in [('ties',1,7),('decode',4,19),('prefill',128,257),('long',4096,8193),('wide',14080,14849)]:
        scales=[steps[code][j].contiguous() for code,j in [('k',0),('v',27)]]
        loc=torch.randperm(slots-1,device=device)[:n]+1
        if n in (1,128):loc=loc.int()
        src=torch.randn((n,2,4,128),device=device,dtype=torch.float32).to(torch.bfloat16)
        if case=='ties':
            scales=[torch.ones_like(s) for s in scales]
            src.copy_(((torch.arange(src.numel(),device=device)%299)-149.5).reshape(src.shape))
        bufs=[torch.full((slots,4,128),-128,device=device,dtype=torch.int8) for _ in range(2)]
        store(src[:,0],src[:,1],*scales,loc,*bufs)
        for j in range(2):
            expect=torch.full_like(bufs[j],-128)
            q=torch.round(src[:,j].float()/scales[j]).clamp(-127,127).to(torch.int8)
            expect.index_copy_(0,loc.long(),q)
            if not torch.equal(expect,bufs[j]):raise RuntimeError('write mismatch '+case+' KV='+str(j))
            out=read(bufs[j],scales[j])
            if not torch.equal(out,(expect.float()*scales[j]).bfloat16()):raise RuntimeError('read mismatch '+case+' KV='+str(j))
        checks.append(dict(case=case,n=n,slots=slots,write_equal=True,read_equal=True))
    return checks

@triton.jit
def _kv_pair(K, V, KS, VS, OUTK, OUTV, POS, SLOTS:tl.constexpr, INDEXED:tl.constexpr):
    pid=tl.program_id(0)
    if INDEXED:
        row=tl.load(POS+pid).to(tl.int32)
    else:
        row=pid
    col=tl.arange(0,512)
    offset=row*512+col
    valid=(row>=0)&(row<SLOTS)
    k=tl.load(K+offset,mask=valid,other=0).to(tl.float32)*tl.load(KS+col)
    v=tl.load(V+offset,mask=valid,other=0).to(tl.float32)*tl.load(VS+col)
    tl.store(OUTK+offset,k.to(tl.bfloat16),mask=valid)
    tl.store(OUTV+offset,v.to(tl.bfloat16),mask=valid)

def read_pair(k,v,ks,vs,positions,indexed,dst=None):
    if dst is None:
        dst=(torch.empty_like(k,dtype=torch.bfloat16),torch.empty_like(v,dtype=torch.bfloat16))
    grid=positions.numel() if indexed else k.shape[0]
    _kv_pair[(grid,)](k,v,ks,vs,dst[0],dst[1],positions,k.shape[0],indexed,num_warps=4)
    return dst

def test_pair(steps):
    device=steps['k'].device
    checks=[]
    for count in (1,129,764,4348,14332):
        slots=14849 if count>8192 else 8193
        buf=[torch.randint(-127,128,(slots,4,128),device=device,dtype=torch.int32).to(torch.int8) for _ in range(2)]
        scales=[steps[key][i].contiguous() for key,i in [('k',0),('v',27)]]
        ix=torch.randperm(slots,device=device)[:count].clone()
        if count in (1,764):ix=ix.int()
        expected=[read(x,y) for x,y in zip(buf,scales)]
        for indexed in [False,True]:
            dst=tuple(torch.full_like(b,float('nan'),dtype=torch.bfloat16) for b in buf)
            read_pair(*buf,*scales,ix,indexed,dst)
            keep=torch.ones(slots,dtype=torch.bool,device=device)
            if indexed:
                keep.fill_(False)
                keep[ix.long()]=True
            for actual,ref in zip(dst,expected):
                if not torch.equal(actual[keep],ref[keep]):raise RuntimeError('Pair read mismatch')
                if indexed and not torch.isnan(actual[~keep]).all():raise RuntimeError('Unrequested slot written')
        checks.append(dict(count=count,slots=slots,full=True,active=True,untouched=True))
    return checks
