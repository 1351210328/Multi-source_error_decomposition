"""Deterministic artifacts and per-pose physical scoring, including signed paired source changes."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from methods import SOURCES

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+"\n");os.replace(tmp,p)
def ary(v):
    if hasattr(v,"detach"):v=v.detach().cpu().numpy()
    return np.asarray(v,dtype=np.float64)
def truth(t):
    rows=t["targets"]["query"]
    return (np.array([r["total_position_mean_mm"]+r["total_orientation_rotvec_deg"] for r in rows]),
            np.array([[r["contributions"][s]["position_mean_mm"]+r["contributions"][s]["orientation_rotvec_deg"] for s in SOURCES] for r in rows]))
def rmse(v):return np.square(v).sum(-1).mean(0)**.5
def ro(v):return Rotation.from_rotvec(v,degrees=True)
def angle_diff(e,f):return (e*f.inv()).magnitude()*180./np.pi
def evaluate_pair(a,b,pa,pb,source_names):
    ya,sa=truth(a);yb,sb=truth(b);ua,ub=ary(pa["total"]),ary(pb["total"])
    if ua.shape!=ya.shape or ub.shape!=yb.shape or not np.isfinite([ua,ub]).all():raise ValueError("Invalid total output")
    y=np.concatenate((ya,yb));u=np.concatenate((ua,ub));change=yb-ya;pred=ub-ua
    delta=pred[:,:3]-change[:,:3]
    result={"position_mm":float(rmse(u[:,:3]-y[:,:3])),"response_mm":float(rmse(delta)),"true_response_mm":float(rmse(change[:,:3]))}
    if pa.get("orientation_available",True) and pb.get("orientation_available",True):
        result["orientation_deg"]=float(np.square(angle_diff(ro(u[:,3:]),ro(y[:,3:]))).mean()**.5)
        pr=ro(ub[:,3:])*ro(ua[:,3:]).inv();tr=ro(yb[:,3:])*ro(ya[:,3:]).inv()
        result["response_orientation_deg"]=float(np.square(angle_diff(pr,tr)).mean()**.5)
    result["sources"]={}
    if source_names:
        va,vb=ary(pa["parts"]),ary(pb["parts"])
        if va.shape!=sa.shape or vb.shape!=sb.shape or not np.isfinite([va,vb]).all():raise ValueError("Invalid source outputs")
        for z in (pa,pb):
            if np.abs(ary(z["parts"]).sum(1)-ary(z["total"])).max()>5e-5:raise ValueError("Bad closure")
        for name in source_names:
            j=SOURCES.index(name);pv=vb[:,j]-va[:,j];tv=sb[:,j]-sa[:,j];err=pv-tv
            absolute=np.concatenate((va[:,j]-sa[:,j],vb[:,j]-sb[:,j]))
            result["sources"][name]={"position_mm":float(rmse(absolute[:,:3])),"orientation_deg":float(rmse(absolute[:,3:])),
                "response_mm":float(rmse(err[:,:3])),"response_deg":float(rmse(err[:,3:])),
                "true_response_mm":float(rmse(tv[:,:3])),"pred_response_mm":float(rmse(pv[:,:3])),
                "true_response_deg":float(rmse(tv[:,3:])),"pred_response_deg":float(rmse(pv[:,3:]))}
    return result

