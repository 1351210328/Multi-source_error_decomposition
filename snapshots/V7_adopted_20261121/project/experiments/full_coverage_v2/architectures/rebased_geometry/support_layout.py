"""Pose-group membership and loss-free query views shared by support-conditioned estimators."""
import hashlib
import torch


def pose_groups(records, tolerance_deg=.5):
    """Transitive periodic max-axis threshold, deterministic group/fold membership."""
    count=len(records)
    if not count:
        return []
    q=torch.tensor([r['command_joint_deg'] for r in records],dtype=torch.float64)
    neighbors=((q[:,None]-q[None,:]+180).remainder(360)-180).abs().amax(-1)<=tolerance_deg
    pending=set(range(count))
    groups=[]
    adj=neighbors.tolist()
    while pending:
        current=pending.pop()
        group=[current]
        for j in group:
            candidates=[i for i in pending if adj[j][i]]
            group.extend(candidates)
            pending.difference_update(candidates)
        groups.append(group)
    def key(group):
        canonical=min(tuple(round((float(v)+180)%360-180,7) for v in records[i]['command_joint_deg']) for i in group)
        return hashlib.sha256(repr(canonical).encode('ascii')).digest()
    return sorted(groups,key=key)


def as_query(row):
    return {k:row[k] for k in ('command_joint_deg','target_pose','load_group','nominal_flange_pose') if k in row}


