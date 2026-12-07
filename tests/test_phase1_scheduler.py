"""Synthetic workers only. All state, completions and dummy output live in TemporaryDirectory."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from src.model_competition import scheduler_resources as res

ROOT=Path(__file__).resolve().parents[1]
RULES=dict(poll_seconds=.08,max_gpu_util_pct=20,cpu_per_job=24,ram_gib_per_job=64,
           disk_per_job_gib=16,disk_reserve_gib=96,gpu_mib={m:8192 for m in "BEG"})


def hw(n):
    return dict(cpu_total=144,cpu_idle=120,ram_gib=450,disk_gib=230,
                gpus=[dict(uuid=f"mock-{i}",index=i,util_pct=0,free_mib=10000,
                      processes=[],name="simulated") for i in range(n)])


class Resources(unittest.TestCase):
    def test_gpu_inventory_with_compute_processes(self):
        with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"0"}),patch.object(res,"smi",side_effect=[
              [["0","u","A6000","9000","2"]],[["u","352","other python","1000"]]]):
            card,=res.gpu_inventory()
        self.assertEqual((card["name"],card["processes"][0]["pid"]),("A6000",352))

    def test_one_card(self):
        self.assertEqual(res.allocate({},"BE",hw(1),RULES),[("B","mock-0")])

    def test_two_cards(self):
        self.assertEqual(res.allocate({},"BE",hw(2),RULES),[("B","mock-0"),("E","mock-1")])

    def test_three_cards_and_dependency(self):
        self.assertEqual(len(res.allocate({},"BE",hw(3),RULES)),2)
        self.assertEqual(res.allocate({"E":dict(state="RUNNING",gpu="mock-0")},"G",hw(3),RULES),
                         [("G","mock-1")])

    def test_busy_process_utilization_and_vram(self):
        s=hw(3)
        s["gpus"][0]["processes"]=[dict(pid=1)]
        s["gpus"][1]["util_pct"]=80
        s["gpus"][2]["free_mib"]=6000
        self.assertEqual(res.allocate({},"BE",s,RULES),[])

    def test_pinned_pair_ignores_other_cards_and_accepts_idle_residents(self):
        s=hw(4)
        rules=dict(RULES,gpu_allowlist={"B":["mock-2"],"E":["mock-3"],"G":["mock-2","mock-3"]},
                   allow_resident_processes_at_zero=True,max_gpu_util_pct=0,paired_start=True)
        for card in s["gpus"]:
            card["processes"]=[dict(pid=1)]
        self.assertEqual(res.allocate({},"BE",s,rules),[("B","mock-2"),("E","mock-3")])
        s["gpus"][2]["util_pct"]=1
        self.assertEqual(res.allocate({},"BE",s,rules),[])
        self.assertEqual(res.allocate({"E":dict(state="RUNNING",gpu="mock-3")},"G",s,rules),[])
        s["gpus"][2]["util_pct"]=0
        self.assertEqual(res.allocate({"E":dict(state="RUNNING",gpu="mock-3")},"G",s,rules),[("G","mock-2")])
        s["gpus"][3]["free_mib"]=1000
        self.assertEqual(res.allocate({},"BE",s,rules),[])

    def test_frozen_20_epoch_configs(self):
        import hashlib
        folder=ROOT/"configs/deep_learning_competition/formal"
        scope=json.loads((folder/"launch_manifest.json").read_bytes())
        base=json.loads((folder/scope["prerequisites_manifest"]).read_bytes())
        self.assertEqual([scope[k] for k in ("max_epochs","minimum_epochs","full_interval","patience")],[20,15,5,3])
        for m,pin in scope["configs"].items():
            path=ROOT/pin["path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),pin["sha256"])
            self.assertEqual(json.loads(path.read_bytes()),dict(base["tasks"][m]["training"],epochs=20))

    def test_cpu_ram_disk_headroom(self):
        for k,v in dict(cpu_idle=10,ram_gib=32,disk_gib=90).items():
            with self.subTest(k=k):
                self.assertEqual(res.allocate({},"B",dict(hw(1),**{k:v}),RULES),[])


class Fake:
    def __init__(self,path):
        self.control=Path(path)/"ctl"
        self.output=Path(path)/"out"
        self.approval=Path(path)/"approve"
        self.identity=dict(run_id="isolated-fixture",test_authorized=False)
        self.rules=RULES
        self.cli=[sys.executable,"-B",str(Path(__file__).resolve()),"fixture",str(path)]
        self.path=Path(path)
    def approved(self):
        if not self.approval.exists():
            raise PermissionError("pending")
    def resources(self):
        return hw(2)
    def slot_ok(self,m):
        return True
    def command(self,m):
        return self.cli+["dummy",m]
    def completed(self,m):
        return json.loads((self.path/(m+".ok")).read_text())
    def has_completion(self,m):
        return (self.path/(m+".ok")).exists()
    def dependency(self,m):
        if m=="G":
            assert self.completed("B")==dict(seed=17)
    def env(self):
        return dict(os.environ,PYTHONPATH=str(ROOT))
    def finalize(self):
        with (self.path/"comparison").open("x") as f:
            f.write("complete")
        return dict(status="OWNER_REVIEW")


def fixture(path,argv):
    if argv[0]=="dummy":
        model=argv[1]
        with (Path(path)/(model+".launch")).open("x") as f:
            f.write(str(os.getpid()))
        if model=="G":
            assert (Path(path)/"B.ok").exists()
        time.sleep(1.2)
        if model=="B" and (Path(path)/"fail").exists():
            return 2
        (Path(path)/(model+".ok")).write_text('{"seed":17}')
        return 0
    from scripts.auto_train_phase1 import cli
    result=cli(Fake(path),argv)
    if result is not None:
        print(json.dumps(result))
    return 0


@unittest.skipUnless(sys.platform=="linux","requires Linux flock, setsid and /proc")
class Integration(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)
        self.b=Fake(self.path)
        self.b.approval.touch()
    def call(self,*args):
        p=subprocess.run(self.b.cli+list(args),capture_output=True,text=True,timeout=35,
                         env=self.b.env(),check=True)
        return json.loads(p.stdout)
    def until(self, pred):
        path=self.b.control/"orchestrator_state.json"
        for _ in range(200):
            st=json.loads(path.read_text())
            if pred(st):
                return st
            time.sleep(.1)
        self.fail(str(st))
    def finish(self):
        return self.until(lambda s:s["status"] in ("FINISHED","FAILED"))
    def test_parallel_dependency_detachment_and_comparison(self):
        st=self.call("start")
        pid=st["daemon"]["pid"]
        self.assertEqual(os.getsid(pid),pid)
        self.until(lambda s:all((self.path/(m+".launch")).exists() for m in "BE"))
        self.assertFalse((self.path/"G.launch").exists())
        self.assertEqual(self.call("start")["daemon"]["pid"],pid)
        end=self.finish()
        self.assertEqual(end["status"],"FINISHED")
        self.assertEqual(end["final"]["status"],"OWNER_REVIEW")
        self.assertEqual(set(t["state"] for t in end["tasks"].values()),{"COMPLETED"})
    def test_failed_b_cancels_g_e_finishes(self):
        (self.path/"fail").touch()
        self.call("start")
        end=self.finish()["tasks"]
        self.assertEqual([end[m]["state"] for m in "BEG"],["FAILED","COMPLETED","CANCELLED"])
        self.assertFalse((self.path/"G.launch").exists())
    def test_killed_daemon_adopts_workers(self):
        pid=self.call("start")["daemon"]["pid"]
        self.until(lambda s:(self.path/"B.launch").exists() and (self.path/"E.launch").exists())
        os.kill(pid,signal.SIGKILL)
        self.call("resume")
        self.assertEqual(self.finish()["status"],"FINISHED")
        self.assertEqual(len(list((self.b.control/"B").iterdir())),1)
    def test_boot_recovery_replays_lost_intent(self):
        from src.model_competition.scheduler import Dispatcher,save
        d=Dispatcher(self.b)
        self.b.control.mkdir()
        st=d.initial()
        st["tasks"]["B"].update(state="RUNNING",attempt="pre-reboot",gpu="mock-0")
        save(d.state,st)
        self.call("resume")
        self.assertEqual(self.finish()["status"],"FINISHED")
    def test_stop_drain_and_resume(self):
        self.call("start")
        self.until(lambda s:(self.path/"B.launch").exists())
        self.call("stop")
        self.until(lambda s:(self.path/"E.ok").exists())
        self.assertFalse((self.path/"G.launch").exists())
        self.call("resume")
        self.assertEqual(self.finish()["status"],"FINISHED")
    def test_dry_run_zero_footprint(self):
        self.b.approval.unlink()
        result=self.call("dry-run")
        self.assertFalse(result["training_started"])
        self.assertEqual(len(result["eligible_now"]),2)
        self.assertFalse(self.b.control.exists())
    def test_missing_approval_rejected(self):
        self.b.approval.unlink()
        with self.assertRaises(subprocess.CalledProcessError):
            self.call("start")
        self.assertFalse(self.b.control.exists())
    def test_real_backend_never_uses_old_approval(self):
        from scripts.auto_train_phase1 import ProductionBackend
        from src.model_competition import phase1
        b=ProductionBackend()
        b.approval=self.path/"old.json"
        payload=b.approval_payload()
        b.approval.write_text(json.dumps(dict(payload,execution_commit="old")))
        with patch.object(phase1,"release_checks"), self.assertRaises(PermissionError):
            b.approved()
        with patch("sys.stdin.isatty",return_value=False):
            b.confirm_if_interactive()
        self.assertEqual(json.loads(b.approval.read_text())["execution_commit"],"old")

    def test_final_comparison_published_once(self):
        from scripts.auto_train_phase1 import ProductionBackend
        from src.model_competition import phase1_report
        b=ProductionBackend()
        b.output=self.path/"run"
        b.output.mkdir()
        def comparison(directory):
            directory.mkdir()
            for n in ("CHECKPOINT_MANIFEST.json","VALIDATION_COMPARISON.csv","TRAINING_RESULTS.csv",
                      "PHASE1_MODEL_COMPETITION_REPORT.md"):
                (directory/n).write_text("synthetic")
            (directory/"FINAL_MODEL_SELECTION.json").write_text(json.dumps(dict(
                status="OWNER_REVIEW",winner=None,owner_candidates=["B","G"])))
        with patch.object(b,"completed",return_value={"v1_sha256":"synthetic"}),patch.object(
                phase1_report,"report",side_effect=comparison) as callback:
            self.assertEqual(b.finalize(),b.finalize())
            self.assertEqual(callback.call_count,1)
            (b.output/"comparison"/"TRAINING_RESULTS.csv").write_text("changed")
            with self.assertRaises(ValueError):
                b.finalize()

    def test_test_labels_rejected(self):
        from src.models.ger_v0.data import Production
        from types import SimpleNamespace
        obj=Production.__new__(Production)
        for role in ("Test-ID","Test-OOD"):
            with self.assertRaises(KeyError):
                obj.records(role)
            with self.assertRaises(ValueError):
                obj.validation_labels(SimpleNamespace(role=role))


if __name__=="__main__":
    if sys.argv[1:2]==["fixture"]:
        raise SystemExit(fixture(sys.argv[2],sys.argv[3:]))
    unittest.main()
