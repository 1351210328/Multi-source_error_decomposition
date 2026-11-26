"""Support-only median-of-deletions calibration for a fixed total-position predictor."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np

MIXING=(0.0,.25,.5,.75,1.0)
HUBER_MM=.25

def pose_groups(rows):
    q=np.asarray([r['command_joint_deg'] for r in rows],dtype=np.float64)
    q=(q+180.)%360.-180.
    parent=list(range(len(rows)))
    def root(i):
        while i!=parent[i]:
            i,parent[i]=parent[i],parent[parent[i]]
        return i
    for i in range(len(rows)):
        dist=np.max(np.abs((q[:i]-q[i]+180.)%360.-180.),axis=1)
        for j in np.flatnonzero(dist<=.5):
            a,b=root(i),root(int(j));parent[b]=a
    groups=defaultdict(list)
    for i in range(len(q)):groups[root(i)].append(i)
    def order(g):
        key=json.dumps(sorted(tuple(float(v) for v in q[i]) for i in g),separators=(',',':'))
        return sha256(key.encode()).digest()
    return sorted(groups.values(),key=order)

def partitions(groups):
    n=min(4,len(groups))
    return [set(i for g in groups[start::n] for i in g) for start in range(n)]

def geometric_median(points):
    """Smooth Euclidean geometric median in mm, componentwise across independent queries."""
    x=np.asarray(points,dtype=np.float64)
    if x.ndim!=3 or x.shape[-1]!=3 or not len(x):raise ValueError('Expected estimates x queries x 3')
    center=x.mean(0)
    for _ in range(64):
        weights=1./np.sqrt(np.sum((x-center)**2,axis=-1)+1.e-12)
        new=np.sum(weights[:,:,None]*x,axis=0)/weights.sum(0)[:,None]
        if np.max(np.linalg.norm(new-center,axis=-1),initial=0.)<1e-10:
            return new
        center=new
    return center

def as_query(support):
    keys=('command_joint_deg','target_pose','load_group','nominal_flange_pose','fixed_auxiliary_joint_positions_rad')
    return {k:support[k] for k in keys if k in support}

def euclidean_huber(residual):
    distance=np.linalg.norm(residual,axis=-1)
    return np.where(distance<=HUBER_MM,.5*distance**2/HUBER_MM,distance-.5*HUBER_MM)

class SupportMedianCalibration:
    """The predictor takes a public task and returns total XYZ in millimetres."""
    def __init__(self,base_predict):
        self.base_predict=base_predict

    def pair(self,inputs,context,query):
        groups=pose_groups(context)
        task=dict(inputs,support=context,query=query)
        original=np.asarray(self.base_predict(task),dtype=np.float64)
        if len(groups)<3:
            return original,original
        subset=[]
        for hold in partitions(groups):
            sp=[r for i,r in enumerate(context) if i not in hold]
            subset.append(self.base_predict(dict(task,support=sp)))
        return original,geometric_median(subset)

    def condition(self,inputs):
        sp=inputs['support'];groups=pose_groups(sp)
        if len(groups)<4:
            return {'weight':0.,'support_pose_groups':len(groups),'group_huber_loss_mm':[]}
        risk=np.zeros(len(MIXING))
        for hold in partitions(groups):
            kept=[r for j,r in enumerate(sp) if j not in hold];ids=sorted(hold)
            lookup={source:local for local,source in enumerate(ids)}
            frames=[as_query(sp[j]) for j in ids]
            truth=np.array([sp[j]['total_position_error_mm'] for j in ids])
            original,median=self.pair(inputs,kept,frames)
            for j,w in enumerate(MIXING):
                errors=euclidean_huber(original+w*(median-original)-truth)
                risk[j]+=sum(float(errors[[lookup[i] for i in group]].mean()) for group in groups if group[0] in hold)
        risk/=len(groups)
        return {'weight':MIXING[int(np.argmin(risk))],'support_pose_groups':len(groups),'group_huber_loss_mm':risk.tolist()}

    def predict(self,inputs,context=None):
        if context is None:context=self.condition(inputs)
        base,median=self.pair(inputs,inputs['support'],inputs['query'])
        delta=context['weight']*(median-base)
        return {'position_mm':base+delta,'original_mm':base,'bagged_mm':median,'correction_mm':delta,
                'conditioning':context}
