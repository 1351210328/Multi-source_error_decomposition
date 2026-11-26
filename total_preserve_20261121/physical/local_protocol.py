"""Predeclared same-neighborhood support/query sampling, group-disjoint by commanded joint angles.
All selections use only commanded angles, row indices and payload-condition order, never position errors.
"""
import itertools
import numpy as np
from rebuild_v7_20261121.training.bridge import stable

def local_split(scene,budget,seed=20261121):
    """Return (support rows, query rows) from a common 3-proximal-joint neighborhood or None.
    Each root command is weighted equally for placement; each queried pose keeps every associated row.
    """
    q=np.array(scene['geom']['q']);pose=scene['pose'];mass=scene['mass']
    rng=np.random.default_rng(seed)
    # Use the densest of eight randomly nominated anchors; pose selection independent of correctness.
    anchors=rng.permutation(len(q))[:8]
    d=np.deg2rad(q[None,:,:3]-q[anchors,None,:3])
    d=np.rad2deg(np.linalg.norm(np.arctan2(np.sin(d),np.cos(d)),axis=2))
    cnt=(d<=55.).sum(1)
    anchor=int(np.argmax(cnt));ix=np.flatnonzero(d[anchor]<=55.)
    if len(ix)>44:ix=ix[np.argsort(d[anchor,ix])[:44]]
    rng.shuffle(ix)
    # Keep at least 4 disjoint test postures and at least a third for query.
    need=int(np.ceil(budget/5))
    ns=max(need,min(budget,int(np.ceil(len(ix)*.55))))
    if len(ix)-ns<4 or ns<4:return None
    left,right=ix[:ns],ix[ns:]
    # Collapse exact-near duplicate commands even if assigned to opposite sides.
    if (np.max(np.abs(q[left,None,:]-q[None,right,:]),axis=2)<=.5).any():return None
    avail=[]
    for a in left:
        g=[rng.choice(np.flatnonzero((pose==a)&(mass==m))) for m in rng.permutation(np.unique(mass[pose==a]))]
        avail.append(g)
    su=[x[k] for k in range(5) for x in avail if k<len(x)][:budget]
    if len(su)!=budget:return None
    qi=np.flatnonzero(np.isin(pose,right))
    return np.asarray(su),qi

def sample_episodes(scene,sid):
    # Different support budgets share the geometry-only seed and first anchor slate.
    for b in (8,16,32,64):
        key=stable(sid,'local physical validation v1')
        result=local_split(scene,b,key)
        if result is not None:yield b,result[0],result[1]

def installs(role):
    from rebuild_v7_20261121.training import data
    if role not in ('development','calibration','test','heldout_model'):raise ValueError(role)
    rows=data.split(role);kind={}
    for r in rows:kind.setdefault(r['model'],[]).append(r)
    # Standard local dev and locked calibration: one independent install of each named type.
    # Locked new-robot panel: four independent installs per entirely held-out named type.
    n=4 if role=='heldout_model' else 1
    return [r for m in sorted(kind) for r in sorted(kind[m],key=lambda r:r['scene_id'])[:n]]

