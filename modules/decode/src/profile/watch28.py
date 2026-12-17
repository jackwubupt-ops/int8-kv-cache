"""Worker-local CUDA events. No per-step synchronization in forward timing."""
import struct,functools,os,json,math,collections
TAG_FORWARD=1
TAG_DETAIL=2
TAG_KINETO=3
TAG_NCU=4
CURRENT=None

def span(name,fn,*args,**kwargs):
    if CURRENT is None:return fn(*args,**kwargs)
    return CURRENT.measure(name,fn,*args,**kwargs)

class Recorder:
    def __init__(self,torch,backend,pool,control,write,mode):
        self.torch=torch;self.backend=backend;self.pool=pool
        self.control=control;self.buf=None;self.mode=mode;self.write=write
        self.ticket=None;self.events=[];self.kineto=None
    def event(self):
        ev=self.events[self.cursor];self.cursor+=1;ev.record()
        return ev
    def begin(self,ticket,kind,n,index,path):
        self.ticket=ticket;self.kind=kind;self.n=n;self.index=index;self.path=path
        self.step=0;self.fw=[];self.details=[];self.cursor=0
        self.stream=self.torch.cuda.current_stream().cuda_stream
        if not self.events and kind<=2:
            # Warm every event on the current stream before the measured section.
            self.events=[self.torch.cuda.Event(enable_timing=True) for _ in range(2600)]
            for ev in self.events:ev.record()
            self.events[-1].synchronize()
    def measure(self,name,fn,*args,**kwargs):
        a=self.event()
        value=fn(*args,**kwargs)
        b=self.event()
        self.details.append((self.step,self.layer,name,a,b))
        return value
    def detailed(self,fn,*args,**kw):
        global CURRENT
        backend,pool=self.backend,self.pool
        orig=backend.forward_decode;store=pool.set_kv_buffer
        ref=self
        @functools.wraps(orig)
        def decode(this,q,k,v,layer,*extra,**options):
            ref.layer=int(layer.layer_id)
            return ref.measure('attention_with_write',orig,this,q,k,v,layer,*extra,**options)
        @functools.wraps(store)
        def wrapped(*aa,**kk):return ref.measure('write',store,*aa,**kk)
        try:
            backend.forward_decode=decode;pool.set_kv_buffer=wrapped;CURRENT=self
            return fn(*args,**kw)
        finally:
            CURRENT=None;pool.set_kv_buffer=store;backend.forward_decode=orig
    def optional(self,fn,*args,**kw):
        # Only in separate auxiliary engines. One decode step after warmup.
        if self.step!=3:return fn(*args,**kw)
        torch=self.torch
        if self.kind==TAG_KINETO:
            from torch.profiler import profile,ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
                result=fn(*args,**kw)
                torch.cuda.synchronize()
            by_name=collections.defaultdict(list)
            for e in prof.events():
                if str(e.device_type).lower().endswith('cuda'):
                    by_name[e.name].append(float(e.time_range.elapsed_us()))
            self.write(f'{self.mode}_kernels_{self.index}_{self.path}.json',
                dict(profile=self.index,path=self.path,decode_step=self.step,kernels_us=dict(by_name)))
            return result
        orig=self.backend.forward_decode
        @functools.wraps(orig)
        def run(this,q,k,v,layer,*extra,**options):
            if int(layer.layer_id)!=13:return orig(this,q,k,v,layer,*extra,**options)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                result=orig(this,q,k,v,layer,*extra,**options)
                torch.cuda.synchronize()
                return result
            finally:torch.cuda.cudart().cudaProfilerStop()
        try:
            self.backend.forward_decode=run
            return fn(*args,**kw)
        finally:self.backend.forward_decode=orig
    def finish(self):
        self.fw[-1][1].synchronize()
        a0=self.fw[0][0]
        pairs=[[a0.elapsed_time(a),a0.elapsed_time(b)] for a,b in self.fw]
        details=[[k,i,name,a.elapsed_time(b)*1000] for k,i,name,a,b in self.details]
        data=dict(ticket=self.ticket,tag=self.kind,profile=self.index,mode=self.path,forward_ms=pairs,detail_us=details)
        # Export via shared memory. Disk I/O stays outside forward().
        payload=json.dumps(data,separators=(',',':'),allow_nan=False).encode()
        if len(payload)>len(self.buf)-256:raise RuntimeError('Trace buffer overflow')
        self.buf[256:256+len(payload)]=payload
        struct.pack_into('<II',self.buf,160,self.ticket,len(payload))
    def call(self,fn,*args,**kw):
        if self.buf is None:self.buf=self.control()
        ticket,kind,n,index,path=struct.unpack_from('<IIIII',self.buf,128)
        if not kind:return fn(*args,**kw)
        if self.ticket!=ticket:self.begin(ticket,kind,n,index,path)
        if self.step>=n:raise RuntimeError('Extra model forward')
        batch=kw.get('forward_batch')
        if batch is None and len(args)>1:batch=args[1]
        fm=getattr(batch,'forward_mode',None)
        if fm is not None and callable(getattr(fm,'is_decode',None)) and bool(fm.is_decode())!=(self.step>0):
            raise RuntimeError('Forward stage mismatch')
        if self.stream!=self.torch.cuda.current_stream().cuda_stream:raise RuntimeError('Stream drift')
        if kind in (TAG_NCU,TAG_KINETO):
            value=self.optional(fn,*args,**kw)
        else:
            a=self.event()
            value=self.detailed(fn,*args,**kw) if kind==TAG_DETAIL and self.step else fn(*args,**kw)
            b=self.event()
            self.fw.append((a,b))
        self.step+=1
        if self.step==n and kind<=2:self.finish()
        return value

def install(cls,torch,backend,pool,control,write,mode):
    old=cls.forward
    if getattr(old,'_exp28_meter',False):return
    meter=Recorder(torch,backend,pool,control,write,mode)
    @functools.wraps(old)
    def forward(*a,**kw):return meter.call(old,*a,**kw)
    forward._exp28_meter=True
    cls.forward=forward
