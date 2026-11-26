"""Deterministic two-fold tasks in the frozen 4,300-installation standard population.

Public network inputs and supervision stay in separate dictionaries. Array indices and
physical sample identifiers are provenance only and must not be passed to a predictor.
"""
import copy
import hashlib
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
PRODUCTION = PROJECT / "production"
ROOT = PRODUCTION / "strict_v1"
MANIFEST = ROOT / "freeze_audit_v1/standard4300.jsonl"
MANIFEST_SHA256 = "de7e2b38b5f3bcb4617636d420fb793d7d922e0b653f1d752d2191e8445d8762"
BUDGETS = (8,16,32,64)
SOURCES = ("installation","joint","payload","unknown")
COV = ("xx","yy","zz","xy","xz","yz")
SPLITS = ("train","development","calibration","test")

sys.path.insert(0,str(PRODUCTION))
import fast_scene
import task_frame_adapter as frame_adapter

def sha(b):
    return hashlib.sha256(b).hexdigest()

def require(condition,message):
    if not condition:
        raise ValueError(message)

@lru_cache(maxsize=1)
def _manifest():
    blob=MANIFEST.read_bytes()
    require(sha(blob)==MANIFEST_SHA256,"The fixed standard manifest changed")
    records={v["physical_id"]:v for v in map(json.loads,blob.splitlines())}
    require(len(records)==4300 and len({v["parent_fixed_scene_id"] for v in records.values()})==4300,"Invalid standard identities")
    return records

def scene_ids(split):
    require(split in SPLITS,"Unknown split")
    return tuple(fid for fid,v in _manifest().items() if v["splits"]["seen_model_scene_holdout"]==split)

def _as_rows(value):
    arr=np.asarray(value)
    require(arr.ndim==1 and np.issubdtype(arr.dtype,np.integer),"A one-dimensional array of integer row IDs is required")
    require(not arr.size or (arr.min()>=0 and arr.max()<=np.iinfo(np.int32).max),"Source row ID outside supported integer range")
    return np.asarray(arr,dtype=np.int32)

def _readonly(a):
    a.setflags(write=False)
    return a

def _indices_digest(a):
    return sha(np.asarray(a,dtype="<i4").tobytes())

def _cov6(m):
    return np.stack([m[...,i,j] for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))],axis=-1)

def _range(x,size):
    require(len(x)>0 and x.min()>=0 and x.max()<size,"Empty or invalid source row range")

class CoverageScene:
    def __init__(self, fid, frame):
        self.physical_id=fid
        self.frame=frame
        require(fid in _manifest(),"Physical installation is outside the frozen standard cohort")
        record=_manifest()[fid]
        self.parent=record["parent_fixed_scene_id"]
        self.split=record["splits"]["seen_model_scene_holdout"]
        self.model=record["robot_model"]
        self.raw_sha256=record["digests"]["raw"]
        # Frozen readers are allowed to create a cache on missing receipt. This entry point
        # requires an existing frozen cache and never creates or updates a production artifact.
        meta=fast_scene.read(ROOT/"fast_cache"/(fid+".json"))
        require(meta["artifact_sha256"]==record["digests"]["cache_npz"] and meta["source_sha256"]==self.raw_sha256,
                "Frozen raw/cache chain changed")
        official=fast_scene.load_scene(fid,frame=frame,root=ROOT)
        self._official=official.official
        self._cfg,self._model,self._rows,self._by_pose,self._loads=official.raw
        self.groups=tuple(tuple(v) for v in official.groups)
        rows=self._rows
        self.n_rows=len(rows)
        require(official.split==self.split and self.n_rows==record["rows"],"Physical partition or row count mismatch")
        g=np.full(len(self._by_pose),-1,dtype=np.int16)
        for i,group in enumerate(self.groups):
            for pose in group:
                g[int(pose[1:])-1]=i
        require(np.all(g>=0),"Pose cluster missing")
        self.group_by_row=_readonly(g[rows.pose])
        self._pose=rows.pose.astype(np.intp)
        self._mass=rows.mass.astype(np.intp)
        self._base=None
        if frame=="actual_base":
            p=ROOT/"base_views_v2"/(fid+".npz")
            receipt=fast_scene.read(p.with_suffix(".json"))
            require(receipt["source_sha256"]==self.raw_sha256 and receipt["artifact_sha256"]==record["digests"]["base_npz"],
                    "Frozen base-view chain changed")
            self._base=frame_adapter._npz(frame_adapter._stamp(p),receipt["artifact_sha256"],fid,self.raw_sha256)
            for field,expected in (("row_pose_index",rows.pose),("row_load_index",rows.mass),("row_repeat_index",rows.repeat)):
                require(np.array_equal(self._base[field],expected),"Base-view physical row match failed")
        self._numeric=None

    def _columns(self,pattern,labels="xyz"):
        names=[pattern.format(k) for k in labels]
        return self._rows.data[:,[self._rows.cols[k] for k in names]]

    def _arrays(self):
        if self._numeric is not None:
            return self._numeric
        cm=self._columns
        a={"command_joint_deg":cm("joint_angle_ideal_{}_deg",range(1,7))}
        if self.frame=="scene":
            a.update(target_position_mm=cm("tcp_position_ideal_{}_mm"),target_orientation_wxyz=cm("tcp_quaternion_ideal_{}","wxyz"),
                     actual_orientation_wxyz=cm("tcp_quaternion_actual_{}","wxyz"),
                     total_position_observed_mm=cm("position_error_total_{}_mm"),total_orientation_rotvec_deg=cm("orientation_error_total_{}_deg"))
            parts=[cm("position_error_"+s+"_{}_mm") for s in SOURCES[:-1]]+[cm("unknown_mean_{}_mm")]
            a["source_position_mean_mm"]=np.stack(parts,axis=1)
            a["source_orientation_rotvec_deg"]=np.stack([cm("orientation_error_"+s+"_{}_deg") for s in SOURCES],axis=1)
            a["total_position_mean_mm"]=a["source_position_mean_mm"].sum(1)
            cov=cm("unknown_cov_{}_mm2",COV)
            a["unknown_covariance_mm2"]=cov
            a["observation_noise_covariance_mm2"]=cov
        else:
            b=self._base; p=self._pose;m=self._mass
            a.update(target_position_mm=b["target_position_mm"][p],target_orientation_wxyz=b["target_orientation_wxyz"][p],
                     actual_orientation_wxyz=b["actual_orientation_wxyz"][p,m],
                     total_position_observed_mm=b["observed_total_position_mm"],
                     total_orientation_rotvec_deg=b["total_orientation_rotvec_deg"][p,m],
                     total_position_mean_mm=b["total_position_mean_mm"][p,m],source_position_mean_mm=b["source_position_mean_mm"][p,m],
                     source_orientation_rotvec_deg=b["source_orientation_rotvec_deg"][p,m],
                     observation_noise_covariance_mm2=_cov6(b["observation_noise_cov_mm2"][p,m]),
                     unknown_covariance_mm2=_cov6(b["unknown_contribution_cov_mm2"][p,m]))
        self._numeric={k:_readonly(v) for k,v in a.items()}
        return self._numeric

    def episodes(self,n_support,seed,profile="mixed",missing_rate=.5,support_poses=None):
        require(isinstance(n_support,(int,np.integer)) and not isinstance(n_support,bool) and n_support in BUDGETS,"Expected an 8/16/32/64 record support budget")
        n_support=int(n_support)
        p=n_support if support_poses is None else support_poses
        require(isinstance(p,(int,np.integer)) and not isinstance(p,bool) and 1<=p<=n_support and len(self.groups)>=2*p,"Not enough disjoint pose clusters")
        require(profile in self._official.PROFILES and 0<=missing_rate<=1,"Invalid mask profile or rate")
        require(isinstance(seed,(int,np.integer)),"Seed must be an integer")
        seed=int(seed)
        p=int(p)
        rng=random.Random(self._official.stable_seed("full_rows_v2",self.physical_id,seed,n_support,p))
        order=list(range(len(self.groups)));rng.shuffle(order)
        A,B=order[:p],order[p:]
        episodes=[]
        for fold,(support_groups,query_groups) in enumerate(((A,B),(B[:p],A))):
            sr=self._official.sample_support([self.groups[g] for g in support_groups],self._by_pose,n_support,rng)
            query=np.flatnonzero(np.isin(self.group_by_row,query_groups)).astype(np.int32)
            # Query order is independent of source CSV order and public group strings.
            query_rng=np.random.default_rng(self._official.stable_seed("query_order",self.physical_id,seed,n_support,p,fold))
            query_rng.shuffle(query)
            episodes.append(Episode(self,fold,n_support,p,seed,profile,missing_rate,sr,query))
        return tuple(episodes)

class Episode:
    def __init__(self,scene,fold,budget,nposes,seed,profile,rate,sr,qr):
        self.scene=scene;self.fold=fold;self.n_support=budget;self.support_poses=nposes
        self.seed=seed;self.profile=profile;self.missing_rate=rate
        self.support_rows=_readonly(np.asarray(sr,dtype=np.int32))
        self.query_rows=_readonly(qr)
        self._allowed=np.zeros(scene.n_rows,dtype=bool);self._allowed[qr]=True
        self.plan_digest=sha((scene.physical_id+"|"+str(seed)+"|"+str(budget)+"|"+str(nposes)+"|"+str(fold)+
            "|"+_indices_digest(self.support_rows)+"|"+_indices_digest(qr)).encode())
        self._context=None

    def _make_context(self):
        s=self.scene;o=s._official
        masses=sorted(s._loads)
        rng=random.Random(o.stable_seed("anonymous_load_tokens",s.physical_id,self.seed,self.n_support,self.support_poses,self.fold))
        rng.shuffle(masses)
        tokens={m:"g_"+format(rng.getrandbits(96),"024x") for m in masses}
        require(len(set(tokens.values()))==len(tokens),"Opaque token collision")
        self._tokens_by_index=tuple(tokens[m] for m in sorted(masses))
        inp={"scene":o.make_nominal(s._cfg,s._model),"load_groups":{},"support":[],"query":[]}
        truth=o.truth_scene(s._cfg)
        inp["scene"].update({k:o.masked(v) for k,v in truth.items()})
        for m in masses:
            inp["load_groups"][tokens[m]]={k:o.masked(v) for k,v in s._loads[m].items()}
        for idx in self.support_rows:
            row=s._rows[int(idx)]
            inp["support"].append(o.row_input(row,tokens[float(row["payload_mass_kg"])],True))
        mask_seed=o.stable_seed("public_masks",self.seed,s.physical_id,self.n_support,self.support_poses,self.fold,self.profile)
        o.apply_profile(inp,self.profile,random.Random(mask_seed),self.missing_rate)
        completion={"scene":{k:o.completion(v,inp["scene"][k]) for k,v in truth.items()},
                    "load_groups":{tokens[m]:{k:o.completion(v,inp["load_groups"][tokens[m]][k]) for k,v in s._loads[m].items()} for m in masses}}
        meta={"scene_id":s.physical_id,"robot_model":s.model,"split":s.split,"profile":self.profile,
              "sample_seed":self.seed,"profile_seed":mask_seed,"records":{"support":self._provenance(self.support_rows),"query":[]}}
        task={"schema_version":o.VERSION,"inputs":inp,"targets":{"completion":completion,"query":[]},"metadata":meta}
        return frame_adapter.adapt_task(task,s.frame,root=ROOT)

    def _provenance(self,ids):
        result=[]
        for i in ids:
            sid,pose=self.scene._rows.identifiers(int(i))
            result.append({"source_row_0based":int(i),"sample_id":sid,"pose_id":pose})
        return result

    def context(self):
        """Return the verified support episode; do not mutate the cached result."""
        if self._context is None:
            self._context=self._make_context()
        return self._context

    def _check(self,query_rows):
        ids=_as_rows(query_rows);_range(ids,self.scene.n_rows)
        require(self._allowed[ids].all() and len(np.unique(ids))==len(ids),"Query crossed a support/held-back group or repeats a row")
        return ids

    def numeric(self,query_rows):
        """Fast path: separated public arrays, teacher targets, and provenance. Group integers are never exposed."""
        ids=self._check(query_rows);self.context()
        allcols=self.scene._arrays()
        public={k:allcols[k][ids] for k in ("command_joint_deg","target_position_mm","target_orientation_wxyz")}
        public["load_group"]=[self._tokens_by_index[m] for m in self.scene._mass[ids]]
        names=("total_position_mean_mm","total_position_observed_mm","total_orientation_rotvec_deg",
               "source_position_mean_mm","source_orientation_rotvec_deg","unknown_covariance_mm2","observation_noise_covariance_mm2")
        targets={k:allcols[k][ids] for k in names}
        return public,targets,ids

    def task(self,query_rows):
        """Materialize an independent model-compatible dictionary for the requested query block."""
        public,y,ids=self.numeric(query_rows)
        ctx=self.context();s=self.scene
        # Deep-copy editable public/support/teacher metadata once per chunk, never the physical table.
        result=copy.deepcopy(ctx)
        pub_lists=[public[k].tolist() for k in ("command_joint_deg","target_position_mm","target_orientation_wxyz")]
        result["inputs"]["query"]=[dict(command_joint_deg=q,target_pose=dict(position_mm=p,orientation_wxyz=r),load_group=t)
                                   for q,p,r,t in zip(*pub_lists,public["load_group"])]
        yt={k:v.tolist() for k,v in y.items()}
        label={"total_position_mean":1,"total_position_observed":1,"total_orientation":1,"contributions":1,"unknown_covariance":1}
        for i in range(len(ids)):
            z={k:yt[k][i] for k in ("total_position_mean_mm","total_position_observed_mm","total_orientation_rotvec_deg")}
            z["contributions"]={name:{"position_mean_mm":yt["source_position_mean_mm"][i][j],
                "orientation_rotvec_deg":yt["source_orientation_rotvec_deg"][i][j]} for j,name in enumerate(SOURCES)}
            z["unknown_covariance_mm2"]=dict(zip(COV,yt["unknown_covariance_mm2"][i]))
            if s.frame=="actual_base":
                z["observation_noise_covariance_mm2"]=dict(zip(COV,yt["observation_noise_covariance_mm2"][i]))
            z["label_mask"]=label.copy()
            result["targets"]["query"].append(z)
        meta=result["metadata"];meta["records"]["query"]=self._provenance(ids)
        meta["task_id"]=f"{s.physical_id}_{self.fold}_{self.plan_digest[:12]}_{_indices_digest(ids)[:16]}_{s.frame}_{self.profile}"
        meta["coverage"]={"parent_fixed_scene_id":s.parent,"source_csv_sha256":s.raw_sha256,
            "plan_digest":self.plan_digest,"fold":self.fold,"support_poses":self.support_poses,"n_support":self.n_support,
            "seed":self.seed,"missing_rate":self.missing_rate,"scene_rows":s.n_rows}
        meta["sampling"]={"support_records":len(self.support_rows),"query_records":len(ids),
            "support_unique_poses":len(set(s._rows.pose[self.support_rows])),"query_unique_poses":len(set(s._rows.pose[ids])),
            "support_cluster_ids":sorted(set(s.group_by_row[self.support_rows].tolist())),
            "query_cluster_ids":sorted(set(s.group_by_row[ids].tolist())),"method":"complementary frozen pose components, all mass/repeat rows"}
        return result

    def iter_tasks(self,chunk_size=128):
        require(type(chunk_size) is int and chunk_size>0,"chunk_size must be a positive integer")
        for start in range(0,len(self.query_rows),chunk_size):
            yield self.task(self.query_rows[start:start+chunk_size])

@lru_cache(maxsize=8)
def _open(fid,frame):
    return CoverageScene(fid,frame)

def open_scene(physical_id,frame="scene",expected_split=None):
    """Open an immutable standard scene. Explicit expected_split guards train/evaluation callers."""
    require(frame in ("scene","actual_base"),"Unsupported coordinate frame")
    require(physical_id in _manifest(),"Unknown standard physical identity")
    if expected_split is not None:
        require(expected_split in SPLITS and _manifest()[physical_id]["splits"]["seen_model_scene_holdout"]==expected_split,
                "Requested split differs from frozen parent split")
    return _open(physical_id,frame)
