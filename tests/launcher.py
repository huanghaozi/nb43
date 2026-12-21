"""Run with python3 tests/launcher.py. No models, traffic or ARM needed."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import b


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Test(unittest.TestCase):
    def test_lookup_modes(self):
        for mode in ("n", "t", "x"):
            a = SimpleNamespace(mode=mode, plain=False, single=False, fast=False,
                                lane=False, b1="auto", n=32, ref_prep=False, ref_head=False,
                                equal=False, solo=False)
            self.assertEqual(b.configuration(a), (16,False,True))
            self.assertEqual(b.lane_mode(a,True,set()), "fixed")
            a.n = 128
            with self.assertRaises(RuntimeError):
                b.lane_mode(a, True, set())
            a.n = 32
            a.solo = True
            if mode != "t":
                with self.assertRaises(RuntimeError):
                    b.configuration(a)
            else:
                self.assertEqual(b.configuration(a), (16,False,True))

    def test_keep_path_metrics(self):
        for s in ("BLOCK ms/t ffn=17 attn_path=8 head=3 rest=1 n=28",
                  "BLOCK new ms/t ffn=17 attn_path=8 head=3 rest=1 n=14",
                  "SPLIT new ms/t gate_up=10.0 down=5.0 qkv_attn=3 o=2",
                  "FLOW ffn=704 qhelp=704 rms=1440 fallback=0 prefix_rows_pct=62",
                  "PHASE next=15", "LIVE seed=1", "END2END decode_ms=812", "HEAD2 shared=16/16", "SCHED valid=384/384", "TAIL round=2", "TARGET net=21", "ROUNDS ms H40",
                  "CAUSE hit n=2", "SLOW round=3", "NATIVE weights=154/154", "PAIRED net=20 skip=8", "OUTCOME hit_n=6", "MTP mode=probe top1=4/26", "VERIFY single=16 pairs=7",
                  "BUDGET perfect_tps=38.0", "PROPOSE head_same=1 top1=1/31", "SHARE ms S=1/1 F=1/1 P=2/2 same=1",
                  "MATCH net_each=14 base_tps=30 new_tps=31"):
            self.assertEqual(b.metric_line(s),s)
        self.assertEqual(b.metric_line("DFLASH path=/tmp/a n=b file n=20 tps=13"),
                         "DFLASH n=20 tps=13")
        self.assertEqual(b.metric_line("DFLASH path=/tmp/q"),"DFLASH incomplete")

    def test_kv_teams(self):
        for mode,n in [("run",24),("go",24),("v",24),("w",24),("u",24),("m1",24),("m2",24),("r",24),("ab",24),("24",24),("z16",16)]:
            a = SimpleNamespace(mode=mode, plain=False, single=False, fast=False,
                                lane=False, b1="auto", n=32, ref_prep=False, ref_head=False)
            self.assertEqual(b.configuration(a), (n,False,True))
            self.assertEqual(b.lane_mode(a,True,set()),"fixed")
            mask, dual = b.choose(n,False,set(range(32)),set(range(16)),set(range(16,32)))
            self.assertTrue(dual)
            self.assertEqual(mask,list(range(1,n//2+1))+list(range(16,16+n//2)))
            for option in ("fast","single","solo"):
                with self.assertRaises(RuntimeError):
                    b.configuration(SimpleNamespace(**{**vars(a),option:True}))
            a.n = 64
            with self.assertRaises(RuntimeError):
                b.lane_mode(a,True,set())

    def test_live_bounds(self):
        a = SimpleNamespace(mode="go", plain=False, single=False, fast=False, standard=True,
                            lane=False, b1="auto", n=96, ref_prep=False, ref_head=False)
        self.assertEqual(b.configuration(a), (24,False,True))
        self.assertEqual(b.lane_mode(a,True,set()), "fixed")
        for key,value in (("n",97),("n",128),("n",0),("ref_head",True),("ref_prep",True)):
            with self.assertRaises(RuntimeError):
                b.lane_mode(SimpleNamespace(**{**vars(a), key:value}),True,set())
        a.mode = "v"
        with self.assertRaises(RuntimeError):
            b.configuration(a)
        with self.assertRaises(RuntimeError):
            b.lane_mode(a,True,set())

    def test_mtp_release(self):
        for key,version in [(b.MTP,"v0.1.13"),(b.MTP2,"v0.1.14"),(b.MTP3,"v0.1.15"),(b.MTP4,"v0.1.19")]:
            self.check_mtp(key,version)

    def check_mtp(self,asset,version):
        body=b"mtp checkpoint"
        files={asset:dict(bytes=len(body),sha256=digest(body),parts=[asset])}
        parts={asset:[len(body),digest(body)]}
        def fill(f,offset,url,size,key):
            self.assertEqual(url,b.URL+version+"/"+asset)
            self.assertEqual((offset,size,key),(0,len(body),digest(body)))
            f.write(body)
        with tempfile.TemporaryDirectory() as path, patch.object(b,"HOME",Path(path)), \
                patch.object(b,"FILES",files),patch.object(b,"PARTS",parts), \
                patch.object(b,"fetch",side_effect=fill) as get,patch.object(b.shutil,"which",return_value="wget"):
            b.install(asset,hf=True)
            b.install(asset)
            self.assertEqual(get.call_count,1)
            self.assertEqual((Path(path)/asset).read_bytes(),body)

    def test_pair_controls(self):
        args = SimpleNamespace(mode="v", plain=True, single=False, fast=False,
                               lane=False, b1="auto", n=32, ref_prep=False, ref_head=True, old_layout=False)
        self.assertEqual(b.lane_mode(args, True, set()), "fixed")
        args.old_layout = True
        with self.assertRaises(RuntimeError):
            b.configuration(args)
        args.mode = "w"
        with self.assertRaises(RuntimeError):
            b.lane_mode(args, True, set())
        args.ref_head = False
        self.assertEqual(b.configuration(args), (24, False, True))
        self.assertEqual(b.lane_mode(args, True, set()), "fixed")

    def test_t32_release(self):
        with tempfile.TemporaryDirectory() as path:
            d = Path(path)
            files = {b.T32:dict(bytes=3,sha256=digest(b"xyz"),parts=["test-part"])}
            def fill(f, offset, url, size, key):
                self.assertEqual(url,b.URL+"v0.1.6/test-part")
                f.write(b"xyz")
            with patch.object(b,"HOME",d), patch.object(b,"FILES",files), \
                    patch.object(b,"PARTS",{"test-part":[3,digest(b"xyz")]}), \
                    patch.object(b,"fetch",side_effect=fill),patch.object(b.shutil,"which",return_value="wget"):
                b.install(b.T32,hf=True)
                self.assertEqual((d/b.T32).read_bytes(),b"xyz")

    def test_group(self):
        args = SimpleNamespace(mode="j", plain=False, single=False, fast=False,
                               lane=False, b1="auto", n=32, ref_prep=False, ref_head=False, equal=True)
        self.assertEqual(b.configuration(args), (16, False, True))
        self.assertEqual(b.lane_mode(args, True, set()), "fixed")
        for kw in [dict(mode="p16"),dict(single=True),dict(fast=True)]:
            with self.assertRaises(RuntimeError):
                b.configuration(SimpleNamespace(**{**vars(args), **kw}))
        for kw in [dict(n=64),dict(ref_prep=True),dict(b1="legacy")]:
            with self.assertRaises(RuntimeError):
                b.lane_mode(SimpleNamespace(**{**vars(args), **kw}), True, set())

    def test_profile(self):
        args = SimpleNamespace(mode="m", plain=False, single=False, fast=False,
                               lane=False, b1="auto", n=32, ref_prep=False, ref_head=False)
        self.assertEqual(b.configuration(args), (16, False, True))
        self.assertEqual(b.lane_mode(args, True, set()), "fixed")
        for kw in [dict(n=64),dict(ref_prep=True),dict(ref_head=True),dict(b1="legacy")]:
            with self.assertRaises(RuntimeError):
                b.lane_mode(SimpleNamespace(**{**vars(args), **kw}), True, set())
        for k in ("single","fast"):
            with self.assertRaises(RuntimeError):
                b.configuration(SimpleNamespace(**{**vars(args), k: True}))

    def test_host_counts(self):
        a = dict(numa_hint_faults=10, numa_pages_migrated=100)
        z = dict(numa_hint_faults=25, numa_pages_migrated=98)
        self.assertEqual(b.host_delta(a,z), "HOST whole_process_window hints=15 local_hints=? migrated=?")

    def test_three_runs(self):
        lines = ["PLAIN net=32 all=0.780000 eos=0", "MTP top1=6/25",
                 "VERIFY pair_ms=30.400", "DIGEST aabbcc"]
        for changed in ["PLAIN net=32 all=0.800000 eos=0", "PLAIN net=31 all=0.750000 eos=1", "DIGEST changed"]:
            last = [x for x in lines if x.split()[0] != changed.split()[0]] + [changed]
            self.assertFalse(b.repeat_report([lines, lines, last]))
        self.assertTrue(b.repeat_report([lines]*3))
        with self.assertRaises(RuntimeError):
            b.repeat_report([lines, lines, []])
        with patch.object(b, "guard", return_value={}) as guard, \
             patch.object(b, "snapshot", return_value={}), patch.object(b, "stop_reason", return_value=""), \
             patch.object(b, "monitor", return_value=lines) as monitor, patch.object(b.time, "sleep") as sleep:
            b.repeat_check([], {}, [], 120, [], 24)
            self.assertEqual((guard.call_count, monitor.call_count, sleep.call_count), (3,3,2))
        with patch.object(b, "guard", return_value={}), patch.object(b, "snapshot", return_value={}), \
             patch.object(b, "stop_reason", return_value="pressure"), patch.object(b, "monitor", return_value=lines) as monitor:
            with self.assertRaisesRegex(RuntimeError, "pressure"):
                b.repeat_check([], {}, [], 120, [], 24)
            self.assertEqual(monitor.call_count,1)

    def test_whole(self):
        lines = ["PLAIN net=32 all=0.901756 eos=0", "MTP top1=5/26",
                 "VERIFY single=1 single_ms=33.948 pairs=26 pair_ms=33.375", "DIGEST aabbcc",
                 "SCHED graph_ms=32.061 mean_max_gap_ms=0.682", "LIVE rounds=27",
                 "POLICY local=1/1", "NUMA local=1240 sampled=1240", "PAGES pins=24/24",
                 "END2END first_out_ms=314.300", "FOLD distributed=2210"]
        with patch("builtins.print") as out:
            self.assertFalse(b.repeat_report([lines]*3))
            text=" ".join(str(x) for x in out.call_args_list)
            self.assertIn("cap_pair_ms=29.46",text)
            self.assertIn("FOLD distributed=2210",text)
            self.assertIn("over_ms=+101.76",text)
        for flag in ("base","v3","previous","old_pair","old_pages"):
            a = SimpleNamespace(mode="go", plain=False, single=False, fast=False)
            setattr(a,flag,True)
            with self.assertRaises(RuntimeError):
                b.configuration(a)
            a.mode="run"
            self.assertEqual(b.configuration(a),(24,False,True))

    def test_long_check(self):
        lines = ["PLAIN net=96 all=2.39 eos=0","MTP top1=21/74",
                 "VERIFY pairs=74 single=1 pair_ms=31.8 single_ms=36",
                 "DIGEST abcd","LIVE rounds=75","SCHED graph_ms=31 mean_max_gap_ms=0.68",
                 "POLICY local=1/1", "NUMA local=1240 sampled=1240",
                 "PAGES pins=24/24 huge_KiB=1204224", "REGION task_local=1",
                 "ROUTE le40 n=74", "STALL le40 n=74", "SPAN first=1 last=33"]
        with patch("builtins.print") as out:
            self.assertTrue(b.repeat_report([lines]*3,96))
            for part in ("ROUTE le40","REGION task_local","anon_huge_KiB=1204224","SPAN first=1","all_gt40=1"):
                self.assertIn(part,str(out.call_args_list))
            self.assertFalse(b.repeat_report([["PLAIN net=32 all=0.72 eos=0", *lines[1:]]]*3,96))
            with self.assertRaises(RuntimeError):
                b.repeat_report([lines]*3)
        for flags in (dict(previous=True,old_pair=True),dict(base=True,old_pages=True),dict(base=True,previous=True)):
            with self.assertRaises(RuntimeError):
                b.configuration(SimpleNamespace(mode="run",plain=False,single=False,fast=False,**flags))

    def test_run(self):
        args = SimpleNamespace(mode="run", plain=False, single=False, fast=False, no_policy=True,
                               lane=False, b1="auto", n=96, ref_prep=False, ref_head=False)
        self.assertEqual(b.configuration(args), (24, False, True))
        self.assertEqual(b.lane_mode(args, True, set()), "fixed")
        for change in [dict(mode="go"),dict(standard=True),dict(single=True),dict(fast=True)]:
            with self.assertRaises(RuntimeError):
                b.configuration(SimpleNamespace(**{**vars(args), **change}))
        for change in [dict(n=97),dict(ref_head=True),dict(b1="legacy")]:
            with self.assertRaises(RuntimeError):
                b.lane_mode(SimpleNamespace(**{**vars(args), **change}), True, set())

    def test_lane(self):
        args = SimpleNamespace(mode="k", plain=False, single=False, fast=False,
                               lane=False, b1="auto", n=32)
        self.assertEqual(b.configuration(args), (16, False, True))
        self.assertEqual(b.lane_mode(args, True, {"sve2"}), "trial")
        with self.assertRaises(RuntimeError):
            b.lane_mode(args, True, set())
        args.n = 128
        with self.assertRaises(RuntimeError):
            b.lane_mode(args, True, {"sve2"})
        args.mode = "p16"
        self.assertIsNone(b.lane_mode(args, True, {"sve2"}))
        args.lane = True
        self.assertEqual(b.lane_mode(args, True, {"sve2"}), "fixed")
        with self.assertRaises(RuntimeError):
            b.lane_mode(args, False, {"sve2"})
        args.b1 = "legacy"
        with self.assertRaises(RuntimeError):
            b.lane_mode(args, True, {"sve2"})

    def test_fast_shortcut(self):
        args = SimpleNamespace(mode="f", plain=False, single=False, fast=False)
        b.expand_shortcut(args)
        self.assertTrue(args.fast)
        self.assertEqual(b.configuration(args), (16, False, False))
        for name in ["plain","single"]:
            args = SimpleNamespace(mode="f", plain=False, single=False, fast=False)
            setattr(args,name,True)
            with self.assertRaises(RuntimeError):
                b.expand_shortcut(args)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake = root/"wget"
            fake.write_text('#!/bin/sh\nprintf xyz\n')
            fake.chmod(0o700)
            files = {"target":dict(bytes=6, sha256=digest(b"abcxyz"), parts=["a", "b"])}
            parts = {"a":[3,digest(b"abc")], "b":[3,digest(b"xyz")]}
            (root/"target.part").write_bytes(b"abcde")
            with patch.object(b, "HOME", root), patch.object(b, "FILES", files), \
                    patch.object(b, "PARTS", parts), patch.dict(os.environ, PATH=d):
                b.install("target")
                self.assertEqual((root/"target").read_bytes(), b"abcxyz")
                (root/"target").write_bytes(b"xxxxxx")
                with self.assertRaisesRegex(RuntimeError,"SHA256"):
                    b.install("target")
                self.assertEqual((root/"target").read_bytes(), b"xxxxxx")

    def test_placement(self):
        a,b1 = set(range(16)),set(range(16,32))
        for n in [2,4,8,16]:
            mask,dual = b.choose(n,False,a|b1,a,b1)
            self.assertEqual(len(mask), n)
            self.assertNotIn(0,mask)
            self.assertEqual(dual,n>2)
            self.assertEqual(len(set(mask)&b1),n//2 if dual else 0)
        with self.assertRaises(RuntimeError):
            b.choose(16, False, a, a, b1)
        with self.assertRaises(RuntimeError):
            b.choose(16, True, a|b1, a, b1)

    def test_short_modes(self):
        for name, size, single in [("p",4,False),("a",4,True),("p8",8,False),
                                    ("a8",8,True),("p16",16,False)]:
            args = SimpleNamespace(mode=name, plain=False, single=False, fast=False)
            self.assertEqual(b.configuration(args), (size,single,True))
            args.fast = True
            with self.assertRaises(RuntimeError):
                b.configuration(args)
        args = SimpleNamespace(mode="d", plain=False, single=False, fast=False)
        self.assertEqual(b.configuration(args),(4,False,False))
        args.plain = args.single = True
        self.assertEqual(b.configuration(args),(4,True,True))

    def test_page_env(self):
        self.assertEqual(b.placement_env(False, False), {})
        self.assertEqual(b.placement_env(True, True), {"NB_NODES":"0,1"})
        self.assertEqual(b.placement_env(True, False), {"NB_NODES":"0,1","NB_BASE_PAGES":"1"})

    def test_guards(self):
        state = b.snapshot()
        state.update(unresolved=False, host_mib=18000, avail_mib=18000, cpu_quota=None,
                     memory_psi=0, cpu_psi=0, load1=0, oom=0)
        self.assertFalse(b.stop_reason(state))
        for kw in [dict(oom=1),dict(avail_mib=4000),dict(unresolved=True),
                   dict(memory_psi=1.1),dict(cpu_quota=0.5),dict(cpu_psi=21)]:
            self.assertTrue(b.stop_reason({**state,**kw}, state))
        with patch.object(b, "snapshot", return_value={**state, "avail_mib":9500}):
            with self.assertRaises(RuntimeError):
                b.guard([], 2)

    def test_manifest(self):
        for spec in b.FILES.values():
            self.assertEqual(len(spec["sha256"]),64)
            self.assertEqual(sum(b.PARTS[k][0] for k in spec["parts"]),spec["bytes"])

    def test_no_thinking(self):
        self.assertEqual(b.render("你好"), "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_private_and_timeout(self):
        with tempfile.TemporaryDirectory() as d, patch.object(b,"HOME",Path(d)):
            b.private_dir(Path(d))
            # A zero CPU budget can deliver SIGXCPU before the parent checks
            # wall time. Isolate timeout cleanup from unrelated host pressure.
            with patch.object(b,"stop_reason",return_value=None), \
                    self.assertRaisesRegex(RuntimeError, "wall timeout"):
                b.monitor(["/bin/sleep","3"], {}, [min(os.sched_getaffinity(0))], 1, [], {})


if __name__=="__main__":
    unittest.main()
