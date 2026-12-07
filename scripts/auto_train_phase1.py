"""Run on the immutable Linux release. Dry-run and status never authorize training."""
import argparse
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True

from src.model_competition.scheduler_resources import allocate, snapshot


class ProductionBackend:
    def __init__(self):
        from src.model_competition.phase1 import PLAN, digest, plan, revision
        scope,spec,self.output=plan()
        self.rules=scope["scheduler"]
        self.control=self.output.with_name(self.output.name+"_scheduler")
        self.approval=self.output.with_name(self.output.name+"_owner.json")
        self.scope=scope
        self.spec=spec
        self.identity=dict(run_id=scope["run_id"],commit=revision(),protocol_sha256=digest(PLAN),
                           gp_seal=spec["seal_sha256"],test_authorized=False)
        self.cli=[sys.executable,"-B",str(Path(__file__).resolve())]

    def approval_payload(self):
        return dict(action="authorize_phase1_training",execution_commit=self.identity["commit"],
                      protocol_sha256=self.identity["protocol_sha256"],run_id=self.scope["run_id"],
                      test_authorized=False)

    def confirm_if_interactive(self):
        if self.approval.exists() or not sys.stdin.isatty():
            return
        from src.model_competition.phase1 import release_checks
        from src.model_competition.training import record
        release_checks(self.spec)
        token=f"AUTHORIZE {self.scope['run_id']} {self.identity['commit'][:8]}"
        print("Owner approval for formal B/E/G, seed 17, budget 512, full, X6a. Test stays sealed.")
        if input(f"Type {token} to approve: ").strip()!=token:
            raise PermissionError("Owner approval withheld")
        record(self.approval,self.approval_payload())

    def approved(self):
        from src.model_competition.phase1 import release_checks
        release_checks(self.spec)
        if not self.approval.is_file() or json.loads(self.approval.read_bytes())!=self.approval_payload():
            raise PermissionError(f"Phase-one owner approval missing or mismatched: {self.approval}")

    def resources(self):
        hw = snapshot(self.output.parent)
        allowed = self.rules["gpu_allowlist"]["G"]
        hw["gpus"] = [g for g in hw["gpus"] if g["uuid"] in allowed]
        return hw

    def slot_ok(self,m):
        hw=self.resources()
        return bool(allocate({},[m],hw,self.rules))

    def dependency(self,m):
        if m=="G":
            from src.model_competition.phase1 import manifest
            manifest("G",self.approval)

    def env(self):
        return dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(ROOT),OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")

    def command(self,m):
        if m not in ("B","E","G"):
            raise ValueError("Unknown training model")
        return [sys.executable,"-B","-u","-m","src.model_competition.phase1","run",
                "--model",m,"--approval",str(self.approval)]

    def has_completion(self,m):
        return (self.output/m/"v1.json").is_file()

    def completed(self,m):
        from src.model_competition.phase1 import digest, json_read, manifest, verify_artifacts
        root=self.output/m
        cfg=manifest(m,self.approval)
        v=json_read(root/"v1.json")
        if (json_read(root/"identity.json")["config"]!=cfg or v["status"]!="V1_COMPLETE"
                or v["model"]!=m or v["seeds"]!=[17] or v["test_authorized"]):
            raise ValueError("Unverified V1 identity")
        epoch=min(map(int,v["decision"]["keep"]))
        files=v["retained_artifacts"][str(epoch)]["17"]
        if epoch not in v["evaluated"] or files!=json_read(root/f"monitor_{epoch:03d}_17/receipt.json")["artifacts"]:
            raise ValueError("V1 retained checkpoint binding mismatch")
        verify_artifacts(files)
        return dict(v1_sha256=digest(root/"v1.json"),epoch=epoch,model=m,seed=17,
                    files={k:h for k,h in files.items() if Path(k).name in
                           ("main.pt","shadow0.pt","shadow1.pt","shadow2.pt","stats.json")})

    def finalize(self):
        from src.model_competition.phase1 import digest,json_read
        from src.model_competition.phase1_report import report
        from src.model_competition.training import record
        target=self.output/"comparison"
        sources={m:self.completed(m)["v1_sha256"] for m in "BEG"}
        names=["TRAINING_RESULTS.csv","VALIDATION_COMPARISON.csv","CHECKPOINT_MANIFEST.json",
               "FINAL_MODEL_SELECTION.json","PHASE1_MODEL_COMPETITION_REPORT.md"]
        if not target.exists():
            temp=self.output/("comparison_"+uuid4().hex)
            report(temp)
            record(temp/"receipt.json",dict(identity=self.identity,v1=sources,
                   files={n:digest(temp/n) for n in names}))
            temp.rename(target)
        expected=dict(identity=self.identity,v1=sources,files={n:digest(target/n) for n in names})
        if json_read(target/"receipt.json")!=expected:
            raise ValueError("Conflicting comparison receipt")
        selection=json_read(target/"FINAL_MODEL_SELECTION.json")
        return dict(directory=str(target),receipt_sha256=digest(target/"receipt.json"),
                    status=selection["status"],winner=selection["winner"],keep=selection["owner_candidates"])


def cli(backend, argv):
    from src.model_competition.scheduler import Dispatcher
    d=Dispatcher(backend)
    if argv and argv[0]=="_worker" and len(argv)==4:
        return d.worker(argv[1],argv[2],int(argv[3]))
    if argv and argv[0]=="_daemon" and len(argv)==2:
        return d.daemon(int(argv[1]))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("start","resume","stop","status","dry-run"))
    parser.add_argument("--retry-failed",action="store_true",help="Explicitly retry failed attempts on resume")
    args=parser.parse_args(argv)
    if args.retry_failed and args.action!="resume":
        parser.error("--retry-failed requires resume")
    if args.action=="dry-run":
        state=d.initial()
        hw=backend.resources()
        return dict(identity=backend.identity,resources=hw,dependencies={"B":[],"E":[],"G":["B-17 V1_COMPLETE"]},
                    eligible_now=allocate(state["tasks"],"BE",hw,backend.rules),
                    assignments=backend.rules.get("gpu_allowlist"),
                    epochs={k:v["training"]["epochs"] for k,v in backend.spec["tasks"].items()}
                    if isinstance(backend,ProductionBackend) else {},
                    approval_path=str(backend.approval),output=str(backend.output),training_started=False)
    if args.action=="status":
        return d.status()
    if args.action=="stop":
        return d.stop()
    if args.action=="start" and isinstance(backend,ProductionBackend):
        backend.confirm_if_interactive()
    return d.start(resume=args.action=="resume",retry_failed=args.retry_failed)


if __name__=="__main__":
    if sys.platform!="linux":
        raise SystemExit("Use the immutable Linux training release")
    # Child entry points resolve the same source regardless of the caller's working directory.
    os.chdir(ROOT)
    result=cli(ProductionBackend(),sys.argv[1:])
    if result is not None:
        print(json.dumps(result,indent=2,ensure_ascii=False))
