"""Choose using development data then seal candidate, reference, and fixed thresholds."""
from pathlib import Path
import hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent;ST=HERE.parent;ROOT=ST.parents[1]
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
    base=ROOT/'experiments/fixed_tolerance_v5/model/constrained'
    candidates=[]
    for folder in (ST/'mechanics',ST/'mechanics/load_gate'):
        src=folder/'selection.json';d=read(src);k=d['chosen']
        chosen=d['methods'][k];b=d['methods']['incumbent']
        if 'all' in chosen:chosen,b=chosen['all'],b['all']
        score=chosen['joint_position']
        assert np.all(np.array(chosen['source_hits'])>=np.array(b['source_hits'])-1e-12) and score>=b['joint_position'] and chosen['joint_xyz']>=b['joint_xyz']
        candidates.append((score,folder,k))
    cov=read(ST/'covariance/development.json')['all']
    assert np.mean(cov['joint'][1])<np.mean(cov['joint'][0])
    _,folder,k=max(candidates)
    th=ROOT/'experiments/fixed_tolerance_v5/threshold/locked_thresholds.json';t=read(th)
    files=[HERE/'test_frozen.py',HERE/'transfer.py',HERE/'protocol.json',Path(__file__),ST/'covariance/development.json',ST/'mechanics/selection.json',ST/'mechanics/load_gate/selection.json',folder/'best.pt',base/'best.pt',th,*sorted((base/'code').glob('*.py')),*sorted((folder/'code').glob('*.py'))]
    decision=dict(checkpoint=str(folder/'best.pt'),code_dir=str(folder/'code'),selected=k,family=folder.name,position_mm=t['position_threshold_mm'],orientation_deg=t['orientation_threshold_deg'],checksums={str(f.resolve()):h(f) for f in files})
    path=HERE/'lock.json'
    if path.exists():assert read(path)==decision
    else:path.write_text(json.dumps(decision,indent=2))
    print(decision['family'],k)
if __name__=='__main__':main()

