"""Read only frozen source-row identities, near-pose group and condition memberships."""
from functools import lru_cache
import io
import numpy as np
try:
    from .full_coverage import CoverageScene, ROOT, _manifest, fast_scene, require, sha
except ImportError:
    from full_coverage import CoverageScene, ROOT, _manifest, fast_scene, require, sha


class RowIndex:
    episodes = CoverageScene.episodes

    def __init__(self, fid):
        entry=_manifest()[fid]
        self.physical_id=fid
        self.parent=entry["parent_fixed_scene_id"]
        self.raw_sha256=entry["digests"]["raw"]
        self.split=entry["splits"]["seen_model_scene_holdout"]
        self.n_rows=entry["rows"]
        self._official, toolhash=fast_scene.adapter(ROOT)
        path=ROOT/"fast_cache"/(fid+".npz")
        meta=fast_scene.read(path.with_suffix(".json"))
        blob=path.read_bytes()
        require(sha(blob)==entry["digests"]["cache_npz"]==meta["artifact_sha256"],"Frozen row cache SHA differs")
        require(meta["physical_id"]==fid and meta["source_sha256"]==self.raw_sha256 and meta["adapter_sha256"]==toolhash and
                meta["near_deg"]==.5 and meta["rows"]==self.n_rows,"Row cache provenance mismatch")
        with np.load(io.BytesIO(blob),allow_pickle=False) as z:
            require(str(z["source"])==self.raw_sha256 and str(z["scene"])==fid and str(z["schema"])==fast_scene.VERSION,"Row index identity mismatch")
            pose=z["pose"].astype(np.int32)
            mass=z["mass"].astype(np.int32)
            repeat=z["repeat"].astype(np.int32)
            clusters=z["group_by_pose"].astype(np.int32)
        nposes=len(clusters)
        require(nposes==200 and len(pose)==len(mass)==len(repeat)==self.n_rows and 0<=pose.min() and pose.max()<nposes and
                0<=mass.min() and mass.max()<5 and 0<=repeat.min() and repeat.max()<3,"Illegal row/condition codes")
        require(len(np.unique((pose*5+mass)*3+repeat))==self.n_rows and len(np.unique(pose*5+mass))==nposes*5,
                "Duplicate original observation or missing pose/load condition")
        groups=[[] for _ in range(int(clusters.max())+1)]
        names=[f"p{i+1:03d}" for i in range(nposes)]
        for name,c in zip(names,clusters):
            groups[c].append(name)
        require(all(groups) and len(groups)==meta["pose_groups"],"Invalid near-pose component map")
        by_pose={key:{} for key in names}
        # Official sample_support iterates the same ordered per-pose condition pools.
        # Decoded integer condition codes carry order only and never appear as inputs.
        for i,(p,m) in enumerate(zip(pose.tolist(),mass.tolist())):
            by_pose[names[p]].setdefault(m,[]).append(i)
        self.groups=tuple(map(tuple,groups))
        self.group_by_row=clusters[pose]
        self._by_pose=by_pose

@lru_cache(maxsize=4)
def read_index(fid):
    return RowIndex(fid)
