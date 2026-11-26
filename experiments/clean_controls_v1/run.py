"""Reproduce breadth and direct-supervision controls from clean initializations and source snapshots."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from audit.training_partitions import verify_completed

PY = sys.executable
if Path(PY).parent.parent.name != "genshin":
    raise EnvironmentError("Use the genshin environment")
COHORT = "manifests/strict_stage2_pool.json"
PROTO = HERE / "protocol"
RESULTS = ROOT/"experiments"/"results"
MODELS = {
    "clean_scale_stage2_narrow_s29": ("v008", ["--max-train-scenes", "120", "--max-train-models", "8", "--fixed-direct"]),
    "clean_scale_stage2_wide_s29": ("v008", ["--max-train-scenes", "120", "--fixed-direct"]),
    "clean_components_full_s29": ("v009", ["--support-pair-probability",".35", "--fixed-direct"]),
    "clean_components_unsupervised_s29": ("v009", ["--support-pair-probability",".35", "--fixed-direct","--part-coeff","0"]),
    "clean_components_direct_set_s29": ("b001_set", ["--support-pair-probability",".35", "--set-baseline","--total-only"])
}


def execute(program, arguments, output):
    with output.open("x") as stream:
        subprocess.run([PY, "-u", str(PROTO/program), *map(str,arguments)],
                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def evaluate(name, cohort):
    folder=ROOT/"runs"/name
    evidence=verify_completed(folder)
    (HERE/(name+"_training_audit.json")).write_text(json.dumps(evidence,indent=2)+"\n")
    if "scale_stage2" in name and evidence["visited_train_scenes"]!=120:
        raise ValueError("Unequal number of training installations")
    out=RESULTS/(name+"_development")
    execute("virtual_eval.py", ["--cohort",cohort,"--checkpoint",folder/"best.pt",
            "--output",out,"--split","development","--frames","scene","actual_base","--profiles","full","position_only","mixed",
            "--budgets","16","64","--seeds","17","29","41","53","67","--queries","16","--max-scenes","16"],
            ROOT/"logs"/(name+"_development.log"))
    return out


def train(name):
    model, extra = MODELS[name]
    execute("train_protocol.py", ["--source",HERE/model,"--cohort",COHORT,"--run",name,"--steps","1600",
            "--validate-every","400","--val-scenes","10","--queries","16","--threads","1","--seed","29",
            "--lr",".00065","--scene-block","3",*extra], ROOT/"logs"/(name+".log"))
    return evaluate(name,COHORT)


if __name__=="__main__":
    known={}
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks={pool.submit(train,name):name for name in MODELS}
        for future in as_completed(tasks):
            name=tasks[future]
            try:
                known[name]={"output":str(future.result())}
            except Exception as exc:
                known[name]={"error":repr(exc)}
            (HERE/"outcomes.json").write_text(json.dumps(known,indent=2)+"\n")
    if any("error" in r for r in known.values()):raise RuntimeError("Unfinished comparison")
    for group in ("components","scale_stage2"):
        execute("ablation_report.py",["--runs",*[known[n]["output"] for n in MODELS if group in n],
                "--output",HERE/(group+"_comparison.json")],HERE/(group+"_comparison.log"))

