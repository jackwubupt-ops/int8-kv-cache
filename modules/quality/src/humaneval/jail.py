"""Trusted bootstrap for one offline test. The model program is only parsed after lockdown."""
import sys,os,ctypes as C,resource,errno,platform,ast,random,io,json,importlib,builtins,socket
finish=os._exit
def restrict():
    if sys.platform!='linux' or platform.machine()!='x86_64' or C.sizeof(C.c_void_p)!=8 or not __debug__:
        raise RuntimeError('Need Linux x86-64 Python with asserts')
    libs=('typing math itertools functools operator collections collections.abc string re numbers '
          'fractions decimal statistics random heapq bisect copy array dataclasses enum cmath hashlib '
          'unicodedata base64 datetime pprint json queue functools textwrap struct string time '
          'calendar itertools bisect types operator codecs zlib graphlib abc difflib sys io '
          'contextlib uuid html html.entities html.parser weakref builtins reprlib warnings').split()
    allowed={name:importlib.import_module(name) for name in libs}
    if os.geteuid()==0:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    if 0 in os.getresuid():raise RuntimeError('Failed to drop root')
    for r,n in ((resource.RLIMIT_CPU,3),(resource.RLIMIT_AS,512<<20),(resource.RLIMIT_CORE,0),
                (resource.RLIMIT_FSIZE,0),(resource.RLIMIT_NOFILE,3)):
        resource.setrlimit(r,(n,n))
    # Classic seccomp filter for Linux AMD64. Default EPERM, incl x32 ABI.
    # No file I/O, network, new threads/processes, kill, exec, ptrace or writable result pipe.
    class Ins(C.Structure):
        _fields_=[('code',C.c_ushort),('jt',C.c_ubyte),('jf',C.c_ubyte),('k',C.c_uint)]
    class Prog(C.Structure):
        _fields_=[('len',C.c_ushort),('filter',C.POINTER(Ins))]
    ld,eq,ret,bits=0x20,0x15,0x06,0x45
    allow,deny=0x7fff0000,0x50000|errno.EPERM
    rules=[(ld,0,0,4),(eq,1,0,0xc000003e),(ret,0,0,0x80000000),(ld,0,0,0)]
    # munmap, brk, rt_sigreturn, sched_yield, getpid, exit, gettimeofday,
    # getrusage, times, gettid, time, futex, clock_gettime, exit_group, getrandom
    for nr in (11,12,15,24,39,60,96,98,100,186,201,202,228,231,318):
        rules.extend([(eq,0,1,nr),(ret,0,0,allow)])
    # mmap only anonymous private RW or R or no access. No executable maps.
    rules.extend([(eq,1,0,9),(ret,0,0,deny),(ld,0,0,32),(bits,0,1,0xfffffffc),(ret,0,0,deny),
                  (ld,0,0,40),(eq,0,1,0x22),(ret,0,0,allow),(ret,0,0,deny)])
    bpf=(Ins*len(rules))(*(Ins(*r) for r in rules))
    prog=Prog(len(bpf),bpf)
    libc=C.CDLL(None,use_errno=True)
    if libc.prctl(38,1,0,0,0)!=0 or libc.prctl(22,2,C.byref(prog),0,0)!=0:
        raise RuntimeError('seccomp unavailable')
    for probe in (lambda:os.open('/dev/null',os.O_RDONLY),lambda:socket.socket(),lambda:os.stat('/')):
        try:probe()
        except PermissionError:pass
        else:finish(91)
    old_import=builtins.__import__
    def safe_import(name,globals=None,locals=None,fromlist=(),level=0):
        if level or name not in allowed:raise ImportError(name)
        return old_import(name,globals,locals,fromlist,level)
    safe=builtins.__dict__.copy()
    safe.update(__import__=safe_import)
    for name in ('exec','compile','breakpoint','open','input','help'):
        safe.pop(name,None)
    return safe

def run(d,safe):
    random.seed(7104)
    ns={'__builtins__':safe,'__name__':'solution'}
    sys.stdout=sys.stderr=io.StringIO()
    entry=d['entry_point']
    try:
        if d['reference']:
            src=d['prompt']+d['code']
        else:
            # Keep the provided imports and helper functions. Require an explicit solution.
            exec(compile(d['prompt'],'prompt','exec'),ns)
            ns.pop(entry,None)
            src=d['code']
        tree=ast.parse(src)
        if not any(isinstance(f,ast.FunctionDef) and f.name==entry for f in tree.body):return 24
        exec(compile(tree,'candidate','exec'),ns)
        if not callable(ns.get(entry)):return 24
        random.seed(7104)
        exec(compile(d['test'],'tests','exec'),ns)
        ns['check'](ns[entry])
        return 20
    except AssertionError:return 21
    except SyntaxError:return 22
    except (PermissionError,ImportError):return 23
    except MemoryError:return 25
    except BaseException:return 26

if __name__=='__main__':
    try:
        data=json.loads(sys.stdin.buffer.read())
        # Free stdin so file denial tests cannot succeed just because the fd table is full.
        os.close(0)
        safe=restrict()
    except BaseException:finish(91)
    try:rc=run(data,safe)
    except BaseException:rc=92
    finish(rc)
