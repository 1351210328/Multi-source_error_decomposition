"""Produce the permutation- and shape-stable deployment revision from immutable v1."""
from pathlib import Path
import shutil
from tools_model import HERE
src=HERE/"inverse_runtime";dst=HERE/"inverse_runtime_v2"
dst.mkdir(exist_ok=True)
def put(path,text):
    if path.exists() and path.read_text()!=text:raise ValueError("Existing artifact would be overwritten")
    if not path.exists():path.write_text(text)
for p in src.glob("*.py"):
    text=p.read_text()
    if p.name=="nonlinear_load.py":
        old='paired=[g for g in ngroups.values() if len({rows[i]["load_group"] for i in g})>1]'
        new='''# The support set is unordered. Canonical pose and token ordering gives fixed
    # folds under arbitrary permutations of arrivals and load-group records.
    paired=[ngroups[q] for q in sorted(ngroups)
            if len({rows[i]["load_group"] for i in ngroups[q]})>1]'''
        assert old in text
        text=text.replace(old,new).replace("pose_groups.append(list(by_token.values()))","pose_groups.append([by_token[t] for t in sorted(by_token)])")
    put(dst/p.name,text)
for name in ("inverse_cache","inverse_fit"):
    text=(HERE/(name+".py")).read_text()
    text=text.replace("inverse_runtime","inverse_runtime_v2").replace("inverse_cache","inverse_cache_v2")
    if name=="inverse_fit":
        text=text.replace('"inv_', '"inv_v2_')
    put(HERE/(name+"_v2.py"),text)

