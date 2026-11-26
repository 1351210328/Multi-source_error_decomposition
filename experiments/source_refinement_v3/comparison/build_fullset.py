"""Reuse the archived exhaustive trainer for independently pretrained set-regression controls."""
from pathlib import Path
import hashlib
from shutil import copy2
HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
ROOT=STAGE.parents[1]
BASE=ROOT/"experiments/full_coverage_v2"
def replace(s,old,new):
    if s.count(old)!=1:raise ValueError("Archived training code does not match the expected original")
    return s.replace(old,new)
def main():
    x=(BASE/"train.py").read_text()
    x=replace(x,'from common import ROOT,STAGE,COHORT', 'sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"experiments/full_coverage_v2"))\nfrom common import ROOT,STAGE,COHORT')
    x=replace(x,'(STAGE/"train.py",STAGE/"common.py"', '(Path(__file__).resolve(),STAGE/"common.py"')
    x=replace(x,'from losses import objective','from losses import objective,total_objective')
    x=replace(x,'for p in model.direct.parameters():p.requires_grad_(False)','if hasattr(model,"direct"):model.direct.requires_grad_(False)')
    x=replace(x,'not torch.isfinite(pred["parts"]).all()','not torch.isfinite(pred.get("parts",pred["total"])).all()')
    x=replace(x,'loss=objective(task,pred,2.,.1)','loss=total_objective(task,pred) if model.total_only else objective(task,pred,2.,.1)')
    x=replace(x,'out=STAGE/"runs"/args.run','out=ROOT/"experiments/source_refinement_v3/comparison/fullset"/args.run')
    x=replace(x,'all components except previously fixed robust direct coefficients','all parameters of the set comparator')
    dest=HERE/"fullset_training.py"
    if dest.exists() and dest.read_text()!=x:raise RuntimeError("Set trainer assembly previously frozen")
    if not dest.exists():dest.write_text(x)
    print(hashlib.sha256(x.encode()).hexdigest())
if __name__=="__main__":main()

