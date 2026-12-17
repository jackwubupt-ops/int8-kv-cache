"""CPU-only validation. Does not exercise CUDA or measure actual model speed."""
import contextlib
import io
import json
import runpy
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'modules/decode/src/dispatch_reuse')]
import build
import audit20
import dispatch
import bench

class OfflineTests(unittest.TestCase):
    def test_report(self):
        import csv
        with (ROOT/'modules/decode/data/EXP20_trials.csv').open() as f:
            rows=list(csv.DictReader(f))
        results=audit20.aggregate(rows)
        self.assertEqual([round(v['delta_pct'],2) for v in results],[-1.27,-0.96,-1.46,-1.39,1.50,-1.19])
        self.assertEqual(sum(r['saved_mib_'+k]==240 for k in ['1','2'] for r in results),10)
        with self.assertRaises(ValueError):
            audit20.aggregate(rows[:-1])

    def test_audit_rejects_corruption(self):
        import csv
        with (ROOT/'modules/decode/data/EXP20_trials.csv').open() as f:
            rows=list(csv.DictReader(f))
        for change in (dict(trial='2'),dict(seconds='0'),dict(output_sha256='x'),
                       dict(order_pair='2'),dict(samples='0'),dict(batch='4')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit20.aggregate([dict(rows[0],**change)]+rows[1:])

    def test_snapshot_build(self):
        with tempfile.TemporaryDirectory() as d:
            for run, spec in build.SNAPSHOTS.items():
                if not spec['source']:continue
                target=build.pack(run,Path(d))
                with zipfile.ZipFile(target) as z:
                    self.assertIsNone(z.testzip())

    def test_grids(self):
        for n in range(1,8194):
            self.assertEqual(dispatch.grid_columns(n),min(32,(n+63)//64))
        for n in [0,8194]:
            with self.assertRaises(ValueError):
                dispatch.grid_columns(n)
        for i in range(6):
            orders=[dispatch.call_order(i,j) for j in range(6)]
            self.assertEqual(orders.count((2,3)),3)
            self.assertEqual(orders.count((3,2)),3)

    def test_launch(self):
        from types import SimpleNamespace
        class Slab:
            def unbind(self,dim):return [SimpleNamespace(view=lambda *args:object()) for _ in range(28)]
            def numel(self):return 28*4*28*128
            def element_size(self):return 2
        launches=[]
        class Kernel:
            def __getitem__(self,grid):
                return lambda *args,**kwargs:launches.append((grid,args,kwargs))
        torch=SimpleNamespace(bfloat16='bf16',empty=lambda *a,**kw:Slab())
        fusion=SimpleNamespace(_parts=Kernel(),_combine=Kernel())
        work=SimpleNamespace(shape=(4,28,32,132),device=0)
        plan=dispatch.DecodePlan(torch,fusion,work,4,(28,128))
        self.assertEqual(len(set(plan.outputs)),28)
        self.assertEqual(plan.nbytes,802816)
        q=SimpleNamespace(contiguous=lambda:'q')
        for i in (0,27,0):
            out=plan.run(i,q,'k','v','sk','sv','loc','ptr',17)
            self.assertIs(out,plan.outputs[i])
            self.assertEqual(launches[-2],((112,17),('q','k','v','sk','sv','loc','ptr',work,32,True),{'num_warps':4}))
            self.assertEqual(launches[-1],((112,),(work,'ptr',out,32),{'num_warps':4}))

    def test_live_comparison_and_fail_closed(self):
        # Exercise the actual controller. CUDA results below are fixtures.
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            root=Path(d)
            target=build.pack('EXP21',root)
            with patch.object(sys,'argv',[str(target)]):
                cli=runpy.run_path(str(target),run_name='lib')
                plan=cli['getplan'](False)
            with patch.object(bench,'ROOT',root),patch.object(bench,'MODE','fused'):
                (root/'control.bin').write_bytes(bytes(4096))
                ref={'relative_l2':0}
                item=dict(repeat_staged=True,repeat_fused=True,identical=True,direct=dict(relative_l2=0,max_abs=0,
                    numel=3584,different=0,outside_element_limit=0))
                lens=[[1],[63,64,65,129],[129]*4,[1025],[1087]*4,[4096],[8192]]
                bench.write('attention_checks.json',[dict(item,lengths=l,staged=ref,fused=ref) for l in lens])
                bench.write('kernel_test.json',[dict(write_equal=True,read_equal=True)]*4)
                bench.write('pair_test.json',[dict(full=True,active=True,untouched=True)]*4)
                bench.write('fused_config.json',dict(plan['config'],stream_interval=1))
                bench.write('fused_pool.json',dict(kv_bytes=8193*28672,dtype='torch.int8',slots=8193))
                for i,(l,b) in enumerate(plan['profiles']):
                    bench.write(f'fused_live_{i}.json',[dict(item,layer=k,batch=b,slots=(l+1)*b,
                        staged_oracle=ref,fused_oracle=ref,fused_sglang=ref,slab_bytes=28*b*28*128*2,cached_exact=True)
                        for k in range(28)])
                class Engine:
                    mismatch=False
                    def generate(self,input_ids,sampling_params):
                        with bench.control() as c:
                            t,m,a,i=struct.unpack_from('<IIII',c,0)
                            l,b=plan['profiles'][i]
                            n=sampling_params['max_new_tokens']
                            struct.pack_into('<IIII',c,64,t,m,n-1,b*sum(range(l+1,l+n)))
                        return [dict(output_ids=[int(self.mismatch and m==3)]*n) for _ in range(b)]
                engine=Engine()
                bench.benchmark(engine,plan)
                state=cli['summarize'](root,plan)
                self.assertEqual(state,'REVIEW') # mock tokens do not match the historical SHA
                cli['pack'](root,state)
                with zipfile.ZipFile(root/'exp21_results.zip') as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertEqual(sum(len(r['trials']) for r in json.loads(archive.read('rows.json'))),72)
                bad=bench.read_file('rows.json')
                bad[1]['trials'][0]['ack'][2]=0
                bench.write('rows.json',bad)
                with self.assertRaisesRegex(RuntimeError,'signature'):
                    cli['summarize'](root,plan)
                engine.mismatch=True
                with self.assertRaisesRegex(RuntimeError,'Token mismatch'):
                    bench.benchmark(engine,plan)
                cli['pack'](root,'FAILED')
                with zipfile.ZipFile(root/'exp21_diagnostics.zip') as archive:
                    self.assertIn('mismatch.json',archive.namelist())

if __name__=='__main__':
    unittest.main()
