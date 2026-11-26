"""Matched native paired observation budgets; hashes identify a task independently of method."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from itertools import product
STAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STAGE))
FRAMES=("scene","actual_base")
PROFILES=("full","mixed","position_only")
BUDGETS=((16,16),(64,32))
TRAIN_SEEDS=(103,211)
EVAL_SEEDS={"development":397,"blind":719}
def task_key(x):
    return sha256(json.dumps(x,separators=(",",":"),sort_keys=True).encode()).hexdigest()
def episode_id(x):
    identity=[x[k] for k in ("parent","variant","frame","profile","seed","n_support","support_poses","n_query")]+[0]
    return "paired_v3_"+sha256(json.dumps(identity,separators=(",",":")).encode()).hexdigest()
def cases(variants,seed):
    items=[]
    for obj in variants:
        for frame,profile,(budget,poses) in product(FRAMES,PROFILES,BUDGETS):
            c={"parent":obj["parent"],"variant":obj["variant"],"mechanism":obj["mechanism"],"model":obj["model"],
               "brand":obj["brand"],"frame":frame,"profile":profile,"n_support":budget,"support_poses":poses,"n_query":24,"seed":seed}
            items.append(c)
    if seed in TRAIN_SEEDS:
        ep=TRAIN_SEEDS.index(seed)
        return sorted(items,key=lambda v:sha256(f"49031/{ep}/{episode_id(v)}".encode()).hexdigest())
    return sorted(items,key=task_key)
def read_pair(x):
    from pairs.dataset import load_pair
    params={k:x[k] for k in ("frame","profile","n_support","support_poses","n_query","seed")}
    return load_pair(x["parent"],x["variant"],**params)

