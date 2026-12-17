"""Experimental 28:4 grouped-query decode. One query per request, paged KV indexed by physical row.
Softmax per 64-token partition followed by a second FP32 combine kernel.
"""
import torch,triton
import triton.language as tl

@triton.jit
def _parts(Q,K,V,KS,VS,IDX,PTR,WORK,NS:tl.constexpr,FUSED:tl.constexpr):
    bh=tl.program_id(0)
    part=tl.program_id(1)
    b=bh//28
    head=(bh%28)//7
    begin=tl.load(PTR+b).to(tl.int32)
    length=tl.load(PTR+b+1).to(tl.int32)-begin
    if part*64<length:
        t=part*64+tl.arange(0,64)
        d=tl.arange(0,128)
        valid=t<length
        row=tl.load(IDX+begin+t,mask=valid,other=0).to(tl.int32)
        off=row[:,None]*512+head*128+d[None,:]
        q=tl.load(Q+bh*128+d).to(tl.float32)
        k=tl.load(K+off,mask=valid[:,None],other=0).to(tl.float32)
        if FUSED:
            sk=tl.load(KS+head*128+d)
            k=(k*sk[None,:]).to(tl.bfloat16).to(tl.float32)
        score=tl.sum(k*q[None,:],axis=1)*0.08838834764831845
        score=tl.where(valid,score,-float('inf'))
        mx=tl.max(score,axis=0)
        weight=tl.exp(score-mx)
        den=tl.sum(weight,axis=0)
        v=tl.load(V+off,mask=valid[:,None],other=0).to(tl.float32)
        if FUSED:
            sv=tl.load(VS+head*128+d)
            v=(v*sv[None,:]).to(tl.bfloat16).to(tl.float32)
        acc=tl.sum(v*weight[:,None],axis=0)
        base=(bh*NS+part)*132
        tl.store(WORK+base+d,acc)
        tl.store(WORK+base+128,mx)
        tl.store(WORK+base+129,den)

@triton.jit
def _combine(WORK,PTR,OUT,NS:tl.constexpr):
    bh=tl.program_id(0)
    b=bh//28
    length=(tl.load(PTR+b+1)-tl.load(PTR+b)).to(tl.int32)
    p=tl.arange(0,NS)
    d=tl.arange(0,128)
    base=(bh*NS+p)*132
    valid=p*64<length
    mx=tl.load(WORK+base+128,mask=valid,other=-float('inf'))
    den=tl.load(WORK+base+129,mask=valid,other=0.)
    w=tl.exp(mx-tl.max(mx,axis=0))
    acc=tl.load(WORK+base[:,None]+d[None,:],mask=valid[:,None],other=0.)
    y=tl.sum(acc*w[:,None],axis=0)/tl.sum(den*w,axis=0)
    tl.store(OUT+bh*128+d,y.to(tl.bfloat16))

def workspace(device,parts=32):
    return torch.empty((4,28,parts,132),dtype=torch.float32,device=device)

def decode(q,k,v,ks,vs,loc,ptr,work,fused):
    # The guards on shapes/slot indices are outside the timed Triton kernels.
    b=q.shape[0]
    ns=work.shape[2]
    qq=q.contiguous()
    out=torch.empty((b,28,128),device=q.device,dtype=torch.bfloat16)
    grid=min(ns,(loc.numel()+63)//64)
    _parts[(b*28,grid)](qq,k,v,ks,vs,loc,ptr,work,ns,fused,num_warps=4)
    _combine[(b*28,)](work,ptr,out,ns,num_warps=4)
    return out

def reference(q,k,v,loc,ptr):
    old=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        return _reference(q,k,v,loc,ptr)
    finally:
        torch.backends.cuda.matmul.allow_tf32=old

def _reference(q,k,v,loc,ptr):
    # Independent FP32 oracle from materialized BF16 K/V. Do not use TF32.
    q=q.reshape(-1,4,7,128).float()
    results=[]
    offsets=ptr[:len(q)+1].cpu().tolist()
    for j,(left,right) in enumerate(zip(offsets,offsets[1:])):
        rows=loc[left:right].long()
        kk=k.index_select(0,rows).float().transpose(0,1)
        vv=v.index_select(0,rows).float().transpose(0,1)
        probs=torch.softmax(torch.bmm(q[j],kk.transpose(1,2))*(128**-.5),dim=-1)
        results.append(torch.bmm(probs,vv).reshape(28,128))
    return torch.stack(results)

def error(x,ref):
    a=x.float().reshape(-1);b=ref.float().reshape(-1)
    delta=a-b
    values=torch.stack([delta.abs().max(),delta.norm()/b.norm().clamp_min(1e-8)]).tolist()
    if not all(0<=v<float('inf') for v in values):raise RuntimeError('Non-finite attention output')
    return dict(max_abs=values[0],relative_l2=values[1])

def compare(staged,fused,ref,limits):
    if staged.shape!=fused.shape or staged.shape!=ref.shape or staged.dtype!=fused.dtype:
        raise RuntimeError('Attention shapes or dtypes differ')
    a=staged.float().reshape(-1);b=fused.float().reshape(-1)
    diff=(a-b).abs()
    bound=limits['element_atol']+limits['element_rtol']*torch.maximum(a.abs(),b.abs())
    d=error(fused,staged)
    d.update(different=int((a!=b).sum().item()),numel=a.numel(),
             outside_element_limit=int((diff>bound).sum().item()))
    if d['different']:
        i=int(diff.argmax().item())
        d['worst']=dict(flat_index=i,staged=a[i].item(),fused=b[i].item(),reference=ref.reshape(-1)[i].item())
    return d

def tests(plan):
    torch.manual_seed(7104)
    torch.backends.cuda.matmul.allow_tf32=False
    device='cuda'
    results=[]
    for lengths in ([1],[63,64,65,129],[129,129,129,129],[1025],[1087]*4,[4096],[8192],[3969,3969],[4031,4031],[8065],[3583]*4,[7103]*2):
        b=len(lengths)
        ptr=torch.tensor([0]+list(lengths),device=device,dtype=torch.int32).cumsum(0,dtype=torch.int32)
        slots=14848 if sum(lengths)>8192 else 8192
        loc=torch.randperm(slots,device=device)[:sum(lengths)]+1
        if b==4:loc=loc.int()
        q=torch.randn((b,28,128),device=device).bfloat16()
        k,v=[torch.randint(-127,128,(slots+1,4,128),device=device,dtype=torch.int32).to(torch.int8) for _ in range(2)]
        ks,vs=[(torch.rand(4,128,device=device)+.5)/80 for _ in range(2)]
        kd,vd=[(x.float()*s).bfloat16() for x,s in [(k,ks),(v,vs)]]
        work=workspace(device,next(ns for ns in (32,64,128) if max(lengths)<=64*ns))
        ref=reference(q,kd,vd,loc,ptr)
        work.zero_()
        a=decode(q,kd,vd,ks,vs,loc,ptr,work,False)
        staged_parts=work.clone()
        work.zero_()
        z=decode(q,k,v,ks,vs,loc,ptr,work,True)
        # All padding and unused partitions were zeroed before each launch.
        pd=(staged_parts-work).abs()
        parts=dict(accumulator_max=pd[..., :128].max().item(),score_max=pd[...,128].max().item(),
                   denominator_max=pd[...,129].max().item())
        work.fill_(float('nan'))
        z2=decode(q,k,v,ks,vs,loc,ptr,work,True)
        work.fill_(float('nan'))
        a2=decode(q,kd,vd,ks,vs,loc,ptr,work,False)
        row=dict(lengths=lengths,staged=error(a,ref),fused=error(z,ref),identical=torch.equal(a,z),
                 direct=compare(a,z,ref,plan),partial_abs=parts,
                 repeat_staged=torch.equal(a,a2),repeat_fused=torch.equal(z,z2))
        results.append(row)
        print('Attention test',row,flush=True)
    return results
