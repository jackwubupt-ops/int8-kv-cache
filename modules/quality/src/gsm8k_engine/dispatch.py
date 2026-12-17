"""Serial decode. Retain a separate output slab for each active batch size."""
class DecodePlan:
    def __init__(self, torch, fusion, work, batch, shape):
        self.ns=work.shape[2]
        if self.ns not in (32,64,128) or tuple(work.shape)!=(4,28,self.ns,132) or batch not in (1,2,3,4):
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
