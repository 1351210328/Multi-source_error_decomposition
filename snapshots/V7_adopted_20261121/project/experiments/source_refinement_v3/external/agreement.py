"""Verify exact common rows, frozen public frames and weights before scoring the external endpoints."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from kr300 import HERE,ROOT,RELEASE,SRC,sha,data,scene,calc,stable
from protocol import BUDGETS,MODES,SEEDS,pair_ids,query_ids
from score_external import HIST,read,atomic,check_lock
from benchmark_methods import ARCHIVE,OLD

PREF=HERE/"frozen_protocol.json"
STATIC=("acquire.py","agreement.py","benchmark_methods.py","field_audit.json","data_origin.json","kr300.py","protocol.py",
    "tasks.json","score_external.py","summarize.py","gtpn_arch.py","gtpn_external.py","mass_completion.py","report_external.py",
    "EXTERNAL_PROTOCOL.md","final_interface.py","registered_addendum.md","operator.sh","technical_mass_completion.json","technical_registration.json")
def inventory():
    files=[HERE/n for n in STATIC]+sorted((HERE/"raw").glob("*"))
    nets=[(p/"code",p/"best.pt") for p in ARCHIVE.values()]+[(OLD/"code",OLD/"epoch_2.pt"),(HIST/"code",HIST/"best.pt"),
         (RELEASE/"code",RELEASE/"best.pt"),(SRC/"runs/coverage_v012_std17/code",SRC/"runs/coverage_v012_std17/epoch_2.pt")]
    for folder,ck in nets:files.extend([ck,*sorted(folder.glob("*.py"))])
    files.extend([ROOT/"inference/predict.py",ROOT/"experiments/v001/baselines.py",RELEASE/"predict.py",RELEASE/"observability.py"])
    files.extend((HERE/"technical_cells").glob("*/finished.json"))
    files.extend((HERE/"technical_gtpn").glob("*/finished.json"))
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}
def geometry():
    db=data();mech=scene()["robot_nominal"];rng=np.random.default_rng(58121)
    q=db["q"][rng.choice(len(db["q"]),72,replace=False)]
    start=np.broadcast_to(np.eye(4),(len(q),4,4)).copy()
    for i,f in enumerate(mech["joint_frames"]):
        r=Rotation.from_rotvec(q[:,i,None]*np.asarray(f["axis_in_joint_frame"])).as_matrix()
        rot=np.broadcast_to(np.eye(4),(len(q),4,4)).copy();rot[:,:3,:3]=r
        start=start@np.asarray(f["parent_to_joint_matrix_m"])@rot@np.linalg.inv(np.asarray(f["child_to_joint_matrix_m"]))
    tip=start@mech["last_body_to_tcp_matrix_m"]
    ref=calc(q)[1]
    dp=float(np.max(np.linalg.norm(tip[:,:3,3]*1000-ref[:,:3,3],axis=1)))
    dr=float(np.max(np.abs(tip[:,:3,:3]-ref[:,:3,:3])))
    assert dp<1e-8 and dr<1e-11
    return dict(n=len(q),max_3d_position_diff_mm=dp,max_rotation_matrix_abs_diff=dr)
def splits():
    db=data();tasks=read(HERE/"tasks.json")
    assert len(tasks)==len(BUDGETS)*len(SEEDS)*len(MODES)*2
    for key,it in tasks.items():
        w=it["workspace"];s=np.asarray(it["support_ids"]);q=query_ids(db,w,it["mode"])
        assert len(s)==it["budget"] and len(np.unique(db["group"][s]))==len(s)//2 and len(set(s))==len(s)
        assert not set(db["group"][s])&set(db["group"][q])
        assert all(db["roles"][s]=="support") and all(db["roles"][q]=="query")
        assert stable(*map(int,q))==it["query_sha256"]
        assert {str(k):len(v) for k,v in pair_ids(db,q).items()}==it["paired_exact"]
        assert w==(3-db["ws"][s][0] if it["mode"]=="workspace_transfer" else db["ws"][s][0])
    return {str(w):{k:int(np.count_nonzero((db["ws"]==w)&(db["roles"]==k)))
        for k in ("technical","support","query")} for w in (1,2)}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["freeze","verify","admit"])
    a=p.parse_args().action
    checks=dict(inputs=inventory(),geometry=geometry(),group_roles=splits(),
          scope="Frozen before any formal on this external source. Technical target group disjoint from support and unseen queries.")
    if a=="freeze" and not PREF.exists():
        if (HERE/"registration.json").exists() or (HERE/"scores").exists():raise RuntimeError("External formal outputs already exist")
        atomic(PREF,checks)
    else:
        if checks!=read(PREF):raise ValueError("External protocol identity changed")
    if a=="admit":
        lock=check_lock()
        select=HERE.parent/"selection/locked.json"
        un=read(HERE.parent/"selection/external_unlock.json")
        if not any(un.get(k)==sha(select) for k in ("selection_sha256","locked_sha256")):
            raise ValueError("External release lacks exact preceding selection-file hash")
        if un.get("checkpoint_sha256",lock["weights_sha256"])!=lock["weights_sha256"]:raise ValueError("Checkpoint mismatched")
        atomic(HERE/"admission.json",dict(protocol_sha256=sha(PREF),internal=lock))
    print(a,sha(PREF),checks["geometry"],flush=True)
if __name__=="__main__":main()
