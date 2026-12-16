"""Reuse only within a serial, fixed-batch decode on one CUDA stream.

The result is borrowed until the next decode of the same layer. No overlap,
graphs, reordered layers or retained attention outputs are supported.
"""
def grid_columns(slots):
    if not 1 <= slots <= 8193:
        raise ValueError('Invalid slot count')
    return min(32,(slots+63)//64)

def call_order(profile,block):
    # Counterbalance the first timed arm as well as within-profile order.
    return (2,3) if (profile+block)%2==0 else (3,2)

class DecodePlan:
    def __init__(self, torch, fusion, work, batch, shape):
        if tuple(work.shape)!=(4,28,32,132) or batch not in (1,4):
            raise RuntimeError('Unsupported workspace')
        self.batch=batch
        self.shape=tuple(shape)
        self.slab=torch.empty((28,batch,28,128),device=work.device,dtype=torch.bfloat16)
        self.outputs=[layer.view(batch,*shape) for layer in self.slab.unbind(0)]
        self.work=work
        self.launch=[None]+[fusion._parts[(batch*28,g)] for g in range(1,33)]
        self.reduce=fusion._combine[(batch*28,)]
        self.nbytes=self.slab.numel()*self.slab.element_size()

    def run(self, layer, q, ki, vi, ks, vs, loc, ptr, grid):
        # Same kernels, grid, NS, strides and precision as fusion.decode.
        # Caller checks batch, dtype, layer order and stream before dispatch.
        dst=self.outputs[layer]
        self.launch[grid](q.contiguous(),ki,vi,ks,vs,loc,ptr,self.work,32,True,num_warps=4)
        self.reduce(self.work,ptr,dst,32,num_warps=4)
        return dst
