"""Re-score all four legacy robots with the final source model and identical archived GTPN supports."""
import argparse
import fcntl
from pathlib import Path
import sys
import numpy as np
import torch

STUDY=Path(__file__).resolve().parents[1]
FULL=STUDY.parent/"full_coverage_v2"
sys.path.insert(0,str(FULL/"evaluation"))
import evaluate as real
from inference.predict import load_model_class

def main():
    cli=argparse.ArgumentParser();cli.add_argument("--decision",type=Path,required=True);a=cli.parse_args()
    d=real.read(a.decision);ck=real.ROOT/d["checkpoint"];code=real.ROOT/d["code_dir"]
    if d["checkpoint_sha256"]!=real.digest(ck) or not d["allow_blind"]:raise ValueError("A new study lock is required")
    old=FULL/"evaluation/previous_test_revalidation";old_results=real.read(old/"finished.json")
    folder=STUDY/"real_replay";cells=folder/"cells";cells.mkdir(parents=True,exist_ok=True)
    with (folder/"operator.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        context=dict(candidate=d["candidate"],split="replay of previously examined real test",decision=real.digest(a.decision),
            weights=d["checkpoint_sha256"],source_code=real.digest(Path(__file__)),frozen_parent_results=real.digest(old/"finished.json"))
        if (folder/"protocol.json").is_file() and real.read(folder/"protocol.json")!=context:raise ValueError("Real-score protocol changed")
        real.atomic(folder/"protocol.json",context)
        torch.set_num_threads(1);checkpoint=torch.load(ck,weights_only=True,map_location="cpu")
        model=load_model_class(code)(**checkpoint["model_kwargs"]);model.load_state_dict(checkpoint["state_dict"]);model.eval()
        manifest=real.frozen_manifest();records=real.projected_records(manifest,"test");shift={};maximum=0.
        for r,n,s in real.CASES:
            cell=cells/f"{r}_n{n}_s{s}";original=old/"cells"/cell.name
            if not cell.exists():real.run_cell(model,manifest,records,"test",r,n,s,cell)
            real.verify_cell(cell);real.verify_cell(original)
            if old_results["cell_commits"][cell.name]!=real.digest(original/"commit.json"):raise ValueError("Parent real score changed")
            with np.load(cell/"predictions.npz") as z,np.load(original/"predictions.npz") as frozen:
                for field in ("truth","support","query"):
                    if not np.array_equal(z[field],frozen[field]):raise ValueError("Test inputs changed")
                total_max=float(np.max(np.abs(z["total"]-frozen["total"])))
                if total_max>1e-5:raise ValueError("Real total predictions changed")
                maximum=max(maximum,total_max);delta=z["parts"]-frozen["parts"]
                shift[cell.name]=dict(total_max=total_max,source_shift_mm=np.linalg.norm(delta[:,:,:3],axis=-1).mean(0).tolist(),
                    source_shift_deg=np.linalg.norm(delta[:,:,3:],axis=-1).mean(0).tolist())
        out=real.summarize(folder,manifest,"test",context);real.atomic(folder/"parent_source_drift.json",shift)
        out.update(parent_max_abs_total_difference=maximum,source_drift_sha=real.digest(folder/"parent_source_drift.json"))
        real.atomic(folder/"finished.json",out);print("Legacy test re-evaluated",out["n_cells"],maximum,flush=True)
if __name__=="__main__":main()

