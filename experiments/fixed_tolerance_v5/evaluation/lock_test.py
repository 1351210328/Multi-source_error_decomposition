"""Pin model selection, threshold, code and population before executing candidate tests."""
import argparse
import hashlib
import json
from pathlib import Path
from test_frozen import V4, ROOT, HERE, sha, SIZES, SEED

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--code-dir',type=Path,required=True)
    ap.add_argument('--selection',type=Path,required=True)
    a=ap.parse_args()
    th=HERE.parent/'threshold/locked_thresholds.json'
    t=json.loads(th.read_bytes())
    assert t['distinct_rows']==865685 and t['fixed_factor']==.2
    assert t['model_sha256']==sha(V4/'best.pt')
    paths=[a.checkpoint,a.selection,th,HERE/'test_frozen.py',HERE/'transfer.py',HERE/'PROTOCOL.md',V4/'best.pt',*sorted(a.code_dir.glob('*.py')),*sorted((V4/'code').glob('*.py'))]
    checksums={str(f.resolve()):sha(f) for f in paths}
    reg=dict(checkpoint=str(a.checkpoint.resolve()),code_dir=str(a.code_dir.resolve()),selection=str(a.selection.resolve()),position_mm=t['position_threshold_mm'],
             orientation_deg=t['orientation_threshold_deg'],world='workcell',budgets=list(SIZES),seed=SEED,checksums=checksums)
    path=HERE/'lock.json'
    if path.exists():assert json.loads(path.read_bytes())==reg
    else:path.write_text(json.dumps(reg,indent=2)+'\n')
    print(sha(path))
if __name__=='__main__':main()

