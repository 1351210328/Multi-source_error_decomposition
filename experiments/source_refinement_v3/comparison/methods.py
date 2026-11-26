"""Predictors with explicit, native output applicability on common public support/query inputs."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesRegressor

STAGE=Path(__file__).resolve().parents[1]
ROOT=STAGE.parents[1]
FULL=ROOT/"experiments/full_coverage_v2"
OLD=FULL/"runs/coverage_rebase_std17"
EVAL=ROOT/"experiments/v001"
sys.path[:0]=[str(OLD/"code"),str(EVAL),str(ROOT)]
from inference.predict import load_model_class
from baselines import Conventional

SOURCES=("installation","joint","payload","unknown")
@dataclass(frozen=True)
class Method:
    key:str
    family:str
    sources:tuple=()
    completion:bool=False

CATALOG={
    x.key:x for x in (
      Method("zero","zero-response reference"),
      Method("physical","public nominal chain, linearized parameter identification",SOURCES[:3]),
      Method("gp","per-installation Gaussian-process kernel regression"),
      Method("physical_gp","linearized mechanics plus Gaussian-process residual",SOURCES),
      Method("robust_geometry","robust link geometry, gravity and affine metrology prior"),
      Method("knn","inverse-distance nearest-neighbour regression"),
      Method("extra_trees","randomized regression-tree ensemble"),
      Method("set_total","amortized invariant neural set regression, total output"),
      Method("set_parts","amortized invariant neural set regression with four source heads",SOURCES,True),
      Method("parent","full-data empirical Bayes geometry release",SOURCES,True),
    )
}
ARCHIVE={"set_total":ROOT/"runs/strict_standard_set_total_s17","set_parts":ROOT/"runs/strict_standard_set_parts_s17"}
def load_weights(code,weights):
    ck=torch.load(weights,map_location="cpu",weights_only=True)
    model=load_model_class(Path(code))(**ck["model_kwargs"])
    model.load_state_dict(ck["state_dict"],strict=True)
    return model.eval()

def rotation(q):return Rotation.from_quat(q,scalar_first=True)

def optional3(block):
    raw=block["value"];mask=block["observed_mask"]
    m=np.repeat(bool(mask),3) if not isinstance(mask,list) else np.array(mask,dtype=bool)
    if raw is None:return np.zeros(3),m.astype(float)
    return np.array([float(x) if b else 0. for x,b in zip(raw,m)]),m.astype(float)

def features(public):
    scene=public["scene"];robot=scene["robot_nominal"];rows=public["support"]+public["query"]
    reach=max(1.,robot["reach_reference_mm"]);rated=max(.001,robot["rated_payload_kg"])
    f=[]
    for r in rows:
        q=np.deg2rad(r["command_joint_deg"])
        p=np.asarray(r["target_pose"]["position_mm"])/reach
        rot=rotation(r["target_pose"]["orientation_wxyz"]).as_matrix()[:,:2]
        g=public["load_groups"][r["load_group"]]
        block=g["mass_kg"];v=block["value"];mask=block["observed_mask"]
        if isinstance(mask,list):mask=mask[0]
        if isinstance(v,list):v=v[0]
        mass=float(v)/rated if mask else 0.
        center,cm=optional3(g["com_flange_mm"])
        f.append(np.r_[np.sin(q),np.cos(q),p,rot.ravel(),mass,float(mask),center/100.,cm])
    return np.stack(f)

class LocalRegression:
    def __init__(self,key):self.key=key
    def fit_predict(self,x,y,query):
        if self.key=="knn":
            k=min(6,len(x));dist=np.linalg.norm(query[:,None]-x[None],axis=2)
            # Stable order resolves equal distances reproducibly; all exact matches are averaged.
            idx=np.argsort(dist,kind="stable",axis=1)[:,:k];ds=np.take_along_axis(dist,idx,axis=1)
            w=1./np.maximum(ds,1e-6)**2
            exact=ds<1e-10;w=np.where(exact.any(axis=1,keepdims=True),exact,w);w=w/w.sum(1,keepdims=True)
            return (w[:,:,None]*y[idx]).sum(1)
        forest=ExtraTreesRegressor(n_estimators=48,min_samples_leaf=1,max_features=1.0,n_jobs=1,random_state=971)
        return forest.fit(x,y).predict(query)
    def __call__(self,pub):
        x=features(pub);sup=pub["support"];n=len(sup);nq=len(pub["query"])
        out=np.zeros((nq,6));measured=[]
        if n:
            out[:,:3]=self.fit_predict(x[:n],np.array([r["total_position_error_mm"] for r in sup]),x[n:])
            measured=[i for i,r in enumerate(sup) if r["actual_orientation_wxyz"]["observed_mask"]]
            if measured:
                y=np.stack([(rotation(sup[i]["actual_orientation_wxyz"]["value"])*rotation(sup[i]["target_pose"]["orientation_wxyz"]).inv()).as_rotvec(degrees=True) for i in measured])
                out[:,3:]=self.fit_predict(x[measured],y,x[n:])
        return {"total":torch.tensor(out,dtype=torch.float64),"orientation_available":bool(measured)}

def instantiate(key):
    if key in ARCHIVE:
        run=ARCHIVE[key];return load_weights(run/"code",run/"best.pt")
    if key=="parent":return load_weights(OLD/"code",OLD/"epoch_2.pt")
    if key in ("knn","extra_trees"):return LocalRegression(key)
    if key in CATALOG:return Conventional(key).eval()
    raise KeyError(key)

