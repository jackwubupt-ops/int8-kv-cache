"""Reuse only within a serial, fixed-batch decode on one CUDA stream.

The result is borrowed until the next decode of the same layer. No overlap,
graphs, reordered layers or retained attention outputs are supported.
"""
def partitions(length,batch,tokens,capacity):
    if length<32 or tokens not in (8,64) or batch not in (1,2,4):
        raise ValueError('Expected fixed length, batch 1/2/4 and 8 or 64 new tokens')
    if length+tokens>8192 or (length+tokens)*batch>capacity:
        raise ValueError('Requests exceed the shared pool')
    return next(ns for ns in (32,64,128) if length+tokens<=ns*64)

def verify_step(length,batch,step,slots,ns,capacity):
    if step<1 or length+step>ns*64 or slots!=batch*(length+step) or slots>capacity:
        raise RuntimeError('Unsupported or truncated decode schedule')
    return min(ns,(slots+63)//64)

def call_order(profile,block,rd):
    # Counterbalance the first timed arm as well as within-profile order.
    return (3,4) if (profile+block+rd)%2 else (4,3)

class DecodePlan:
    def __init__(self, torch, fusion, work, batch, shape):
        self.ns=work.shape[2]
        if self.ns not in (32,64,128) or tuple(work.shape)!=(4,28,self.ns,132) or batch not in (1,2,4):
            raise RuntimeError('Unsupported workspace')
        self.batch=batch
        self.shape=tuple(shape)
        self.slab=torch.empty((28,batch,28,128),device=work.device,dtype=torch.bfloat16)
        self.outputs=[layer.view(batch,*shape) for layer in self.slab.unbind(0)]
        self.work=work
        self.launch=[None]+[fusion._parts[(batch*28,g)] for g in range(1,self.ns+1)]
        self.reduce=fusion._combine[(batch*28,)]
        self.nbytes=self.slab.numel()*self.slab.element_size()

    def run(self, layer, q, ki, vi, ks, vs, loc, ptr, grid):
        # Same kernels, grid, NS, strides and precision as fusion.decode.
        # Caller checks batch, dtype, layer order and stream before dispatch.
        dst=self.outputs[layer]
        self.launch[grid](q.contiguous(),ki,vi,ks,vs,loc,ptr,self.work,self.ns,True,num_warps=4)
        self.reduce(self.work,ptr,dst,self.ns,num_warps=4)
        return dst

def capacity(mode):
    if mode[:-1] not in ('native','wide'):raise ValueError('Bad engine name')
    return 14848

def indices(mode,quick):
    ids=[0,1,2]
    if mode.endswith(('2','4')):ids.reverse()
    return ids

def allocation(mode):
    rows=capacity(mode)+1
    native=mode.startswith('native')
    return dict(kv_bytes=rows*28672*(2 if native else 1),scale_bytes=0 if native else 28*2*4*128*4,
        work_bytes=0 if native else 4*28*128*132*4,scratch_bytes=0 if native else rows*2048,
        output_bytes=0 if native else 28*4*28*128*2)


def compact(length,step,ns):
    # Only for rigid equal-length requests with no EOS and no batch shrink.
    width=(length+step+63)//64
    if step<1 or width<1 or width>ns:raise RuntimeError('Unsupported compact width')
    return width

def workload(length,batch,tokens,ns,capacity):
    rows=[]
    for step in range(1,tokens):
        slots=batch*(length+step)
        old=verify_step(length,batch,step,slots,ns,capacity)
        new=compact(length,step,ns)
        if not new<=old or not (new-1)*64<length+step<=new*64:raise ValueError('Grid coverage')
        rows.append((old,new))
    if len(set(rows))!=1:raise ValueError('Profile spans grid boundaries')
    old,new=rows[0]
    return dict(original=old,compact=new,removed_pct=100*(old-new)/old,
            removed_programs_per_call=(old-new)*batch*28*28*(tokens-1))
