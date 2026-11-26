"""Register external groups, support budgets, mass masks and held-out regimes without target-based selection."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from kr300 import HERE,data,stable,sha
import json
BUDGETS=(8,16,32,64)
SEEDS=(17,29,41,53,67)
MODES=("local_known","local_masked","local_unlabelled","middle_mass_transfer","workspace_transfer")
def choose_support(db,workspace,budget,seed,mode):
    """Paired support for mechanical excitation. The query pool is never eligible."""
    mass=db["mass"];g=db["group"]
    seen_ws=3-workspace if mode=="workspace_transfer" else workspace
    allowed=(db["roles"]=="support")&(db["ws"]==seen_ws)
    levels=sorted(set(mass[allowed]))
    if mode=="middle_mass_transfer":levels=[levels[0],levels[-1]]
    groups=defaultdict(dict)
    for i in np.flatnonzero(allowed&np.isin(mass,levels)):
        if mass[i] in groups[g[i]]:raise ValueError("Duplicate experimental conditions within a joint group")
        groups[g[i]][mass[i]]=int(i)
    usable=[k for k in groups if len(groups[k])==len(levels)]
    pairs=[(levels[0],levels[-1])] if len(levels)==2 else [(levels[0],levels[-1]),(levels[0],levels[1]),(levels[1],levels[-1])]
    rows=[]
    for j,k in enumerate(sorted(usable,key=lambda k:stable("external-support",seed,int(k)))[:budget//2]):
        rows.extend(groups[k][m] for m in pairs[j%len(pairs)])
    if len(rows)!=budget:raise ValueError("Insufficient complete measured support groups")
    return rows
def query_ids(db,w,mode):
    mask=(db["roles"]=="query")&(db["ws"]==w)
    if mode=="workspace_transfer":
        # Hold the condition fixed: the middle mass differs between workspaces.
        mask&=np.isin(db["mass"],[4.,120.])
    # In the intermediate-mass transfer endpoint use all query masses, but the headline
    # is middle mass absolute error and reference-to-middle paired response.
    return np.flatnonzero(mask)
def get_groups(db,ids):
    mp=defaultdict(dict)
    for k in ids:
        row=db["group"][k];m=db["mass"][k]
        if m in mp[row]:raise ValueError("Unexpected repeats with same command/mass")
        mp[row][m]=int(k)
    return mp
def pair_ids(db,ids):
    groups=get_groups(db,ids);out=defaultdict(list)
    for gid,m in groups.items():
        if 4. not in m:continue
        for x in sorted(set(m)-{4.}):
            l,r=m[4.],m[x]
            if np.max(np.abs(db["q"][l]-db["q"][r]))>1e-9:continue
            out[x].append([l,r])
    return out
def generate():
    db=data();tasks={}
    for w in (1,2):
        for mode in MODES:
            query=query_ids(db,w,mode);p=pair_ids(db,query)
            for n in BUDGETS:
                for s in SEEDS:
                    key=f"w{w}_{mode}_n{n}_s{s}"
                    sup=choose_support(db,w,n,s,mode)
                    assert not set(db['group'][sup]).intersection(db['group'][query])
                    tasks[key]={"workspace":w,"mode":mode,"seed":s,"budget":n,"support_ids":sup,"query_count":len(query),
                                "query_sha256":stable(*map(int,query)),"paired_exact":{str(k):len(v) for k,v in p.items()}}
    return tasks
if __name__=="__main__":
    tasks=generate()
    dest=HERE/"tasks.json"
    if dest.exists(): assert json.loads(dest.read_bytes())==tasks
    else:dest.write_text(json.dumps(tasks,indent=1)+"\n")
    print("locked tasks",len(tasks),sha(dest))

