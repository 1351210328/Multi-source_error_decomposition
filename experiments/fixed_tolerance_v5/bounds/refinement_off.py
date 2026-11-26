"""Evaluate the underlying v4 source prediction with its source-refinement head disabled."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch
import calibration as c


def init():
    torch.set_num_threads(1)
    global NET
    NET = c.FrozenScenePredictor(c.PARENT,c.PARENT.parent/"code").model.eval()


def run(spec):
    role, fid, _, profile, layout=spec
    if role!="calibration":
        raise ValueError(role)
    sc=c.open_world(fid,expected_split=role)
    dst=c.HERE/"calibration_refinement_off/scenes"/(fid+".npz")
    if dst.exists():
        return
    base=c.HERE/"calibration_parent/scenes"/dst.name
    with np.load(base,allow_pickle=False) as z:
        residual=z["residual"];folds=list(z["fold_digests"])
    err=np.empty((len(c.BUDGETS),sc.n_rows,4,6))
    ds=[]
    with torch.inference_mode():
        for k,b in enumerate(c.BUDGETS):
            seen=np.zeros(sc.n_rows,np.uint8)
            for ep in c.episodes(sc,b,c.SEED,profile=profile,layout=layout):
                ctx=NET.condition(ep.context()["inputs"]);ds.append(ep.plan_digest)
                for start in range(0,len(ep.query_rows),c.CHUNK):
                    ix=ep.query_rows[start:start+c.CHUNK]
                    fields, truth, _ = ep.numeric(ix)
                    query=[dict(command_joint_deg=j.tolist(),target_pose=dict(position_mm=p.tolist(),orientation_wxyz=r.tolist()),load_group=g)
                           for j,p,r,g in zip(fields["command_joint_deg"],fields["target_position_mm"],fields["target_orientation_wxyz"],fields["load_group"])]
                    pub=dict(ep.context()["inputs"],query=query)
                    out=NET.base_prediction(pub,support_cache=ctx)
                    y=np.concatenate((truth["source_position_mean_mm"],truth["source_orientation_rotvec_deg"]),axis=-1)
                    ty=np.column_stack((truth["total_position_mean_mm"],truth["total_orientation_rotvec_deg"]))
                    if not np.array_equal(out["total"].double().numpy()-ty,residual[k,ix]):
                        raise ValueError("Control altered frozen total")
                    err[k,ix]=np.abs(out["parts"].double().numpy()-y)
                    seen[ix]+=1
            if not np.all(seen==1):raise ValueError("Incomplete calibration coverage")
    if ds!=folds or not np.isfinite(err).all():raise ValueError("Control plan or data changed")
    tmp=dst.with_suffix(".tmp."+str(os.getpid()))
    with tmp.open("wb") as f:
        np.savez(f,scene=fid,budgets=c.BUDGETS,residual=residual,source_abs=err,source_max_abs=err.max(2),fold_digests=ds)
    os.replace(tmp,dst)


def main():
    if c.sha(c.PARENT)!=c.BASE_SHA:
        raise ValueError("Archived baseline has changed")
    specs=c.schedule("calibration")
    out=c.HERE/"calibration_refinement_off"; (out/"scenes").mkdir(parents=True,exist_ok=True)
    protocol=dict(split="calibration",role="underlying base_prediction without the later source refinement",
                  checkpoint_sha256=c.BASE_SHA,source_sha256=c.sha(Path(__file__)),sampler_protocol_sha256=c.sha(c.HERE/"calibration_parent/protocol.json"))
    p=out/"protocol.json"
    if p.exists() and c.json.loads(p.read_bytes())!=protocol:raise ValueError("Protocol changed")
    c.put(p,protocol)
    with ProcessPoolExecutor(12,initializer=init,mp_context=mp.get_context("fork")) as pool:
        for i,_ in enumerate(pool.map(run,specs),start=1):
            if i%50==0:print(i,flush=True)
    c.put(out/"complete.json",dict(status="passed",protocol_sha256=c.sha(p),files={r[1]:c.sha(out/"scenes"/(r[1]+".npz")) for r in specs}))


if __name__=="__main__":
    main()
