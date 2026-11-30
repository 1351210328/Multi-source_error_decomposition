"""Low-cost diagnostic at 16 configurations; E uses the d=0 VJM tangent."""
import argparse
import csv
import json
from pathlib import Path
import sys
from hashlib import sha256

V5=Path(__file__).resolve().parents[1]/"geu_v5"
sys.path.insert(0,str(V5))
import numpy as np
from asset_catalog import compile_chain,read_snapshot
from bounded_validation import SCALES,GRAVITY,perturb,rigid,sobol
from geu_v5.mass import inspect_mass,require_complete_mass
from geu_v5.physics import chart_log,chain_frames,gravity_torques
from geu_v5.sampling import nominal_limits


def singular(x):
    s=np.linalg.svd(x,compute_uv=False)
    return ([int(np.count_nonzero(s>s[0]*r)) for r in (1e-5,1e-7,1e-9)],s.tolist())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path);p.add_argument("stage",type=Path)
    p.add_argument("manifest",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    stages={x["path"]:x for x in map(json.loads,a.stage.read_text(encoding="utf8").splitlines())}
    library={m["path"]:m for m in read_snapshot(a.snapshot)["models"]}
    plan=json.loads(a.manifest.read_text(encoding="utf8"))
    rows=[]
    for rep in plan["models"]:
        m=library[rep["path"]]; c=compile_chain(m)
        row=dict(model=m["label"],path=m["path"],G="BLOCKED",E="BLOCKED",q_count=0,G_rank=None,E_difference_rank=None,
                 G_singular=None,E_difference_singular=None,reason="")
        try:
            low,span=nominal_limits(np.deg2rad(np.array(m["audit"]["limits"],float)))
            q=low+span*(sobol(4,.2,4355)+1)/2
            t=rigid(q,c,c["before"])
            w=np.linalg.inv(t)
            dt=[]
            for inc in np.eye(30)*.001:
                before,tool=perturb(c,inc)
                minus,mt=perturb(c,-inc)
                r=chart_log(rigid(q,c,before)@tool@w)-chart_log(rigid(q,c,minus)@mt@w)
                dt.append(r/SCALES/.002)
            r,s=singular(np.stack(dt,axis=-1).reshape(-1,30))
            row.update(G="PASS",q_count=len(q),G_rank=r,G_singular=s)
            mass,com=require_complete_mass(*inspect_mass(m,stages[m["path"]]))
            b,d,o=chain_frames(q,c["before"],c["axes"],c["after"])
            gravity=lambda payload,com_p:gravity_torques(b,d,o,mass,com,t,np.array(payload),np.asarray(com_p),GRAVITY)
            base=gravity(0,[0,0,0]); alternate=gravity(1,[.023,.039,.05])
            # Spatial twist [origin cross axis; axis]. Scaled diagnostic
            # stiffness 1e5 Nm/rad is shared and is never production evidence.
            twist=np.concatenate((1000*np.cross(o,d),d),axis=-1).transpose(0,2,1)
            ed=twist*(.2*(alternate-base)/1e5)[:,None,:]/SCALES[None,:,None]
            r,s=singular(ed.reshape(-1,6))
            row.update(E="PASS",E_difference_rank=r,E_difference_singular=s)
        except (ValueError,KeyError) as error:
            row["reason"]=str(error)
        rows.append(row)
    with a.out.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("Scan",sum(r["G"]=="PASS" for r in rows),sum(r["E"]=="PASS" for r in rows))


if __name__=="__main__":
    main()

