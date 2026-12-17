"""Reuse only within a serial, fixed-batch decode on one CUDA stream.

The result is borrowed until the next decode of the same layer. No overlap,
graphs, reordered layers or retained attention outputs are supported.
"""
def partitions(length,batch,tokens,capacity):
    if length<32 or tokens not in (8,24,64,512) or batch not in (1,2,4):
        raise ValueError('Expected fixed length, batch 1/2/4 and 8/24/64/512 new tokens')
    if length+tokens>8192 or (length+tokens)*batch>capacity:
        raise ValueError('Requests exceed the shared pool')
    return next(ns for ns in (32,64,128) if length+tokens<=ns*64)

def verify_step(length,batch,step,slots,ns,capacity):
    if step<1 or length+step>ns*64 or slots!=batch*(length+step) or slots>capacity:
        raise RuntimeError('Unsupported or truncated decode schedule')
    return min(ns,(slots+63)//64)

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

