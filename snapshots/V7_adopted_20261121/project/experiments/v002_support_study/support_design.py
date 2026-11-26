"""Paired support designs drawn without replacement from one official 64-pose pool."""
from copy import deepcopy
import hashlib
import random


def digest(items):
    return hashlib.sha256('\n'.join(items).encode()).hexdigest()


class SupportPanel:
    def __init__(self, scene, seed, queries):
        self.task=scene.sample_task(n_support=320,n_query=queries,seed=seed,episode=0,
                                  profile='position_only',missing_rate=.5,support_poses=64)
        metadata=self.task['metadata']
        selected=metadata['records']['support']
        records=self.task['inputs']['support']
        groups=self.task['targets']['completion']['load_groups']
        self.order=sorted(groups,key=lambda g:groups[g]['mass_kg']['value'])
        if len(self.order)!=5 or groups[self.order[2]]['mass_kg']['value']<=0:
            raise ValueError('Expected 5 distinct mass groups and a nonzero reference')
        self.matrix={}
        for i,(s,row) in enumerate(zip(selected,records)):
            pose=self.matrix.setdefault(s['pose_id'],{})
            g=row['load_group']
            if g in pose:raise ValueError('Repeated condition in the 320-row pool')
            pose[g]=i
        if len(self.matrix)!=64 or any(len(r)!=5 for r in self.matrix.values()):
            raise ValueError('Master panel does not have exactly 64 poses by five masses')
        self.poses=sorted(self.matrix)
        rng=random.Random(digest([metadata['scene_id'],str(seed),'support-panel-v1']))
        rng.shuffle(self.poses)
        # Stage an independent permutation of the five load levels prior to choosing
        # the rotating, near-balanced subsets. Same schedule in all information modes.
        self.schedule=self.order.copy()
        rng.shuffle(self.schedule)
        self.query_hash=digest([s['sample_id'] for s in metadata['records']['query']])
        if set(self.matrix)&{m['pose_id'] for m in metadata['records']['query']}:
            raise ValueError('Query pose leaked into the support pool')

    def make(self,budget,pairing,mode):
        if budget not in (8,16,32,64) or pairing not in (1,2,4) or mode not in ('hidden','known_mass','known_joints','both'):
            raise ValueError('Invalid pre-specified condition')
        npose=budget//pairing
        ids=[self.matrix[pose][self.schedule[(p+k)%5]]
             for p,pose in enumerate(self.poses[:npose]) for k in range(pairing)]
        task={'inputs':dict(self.task['inputs']),'targets':dict(self.task['targets'])}
        task['inputs']['support']=[self.task['inputs']['support'][i] for i in ids]
        task['inputs']['scene']=deepcopy(self.task['inputs']['scene'])
        task['inputs']['load_groups']=deepcopy(self.task['inputs']['load_groups'])
        task['targets']['completion']=deepcopy(self.task['targets']['completion'])
        hist={g:0 for g in self.order}
        for row in task['inputs']['support']:hist[row['load_group']]+=1
        if min(hist.values())<1 or len(set(ids))!=budget:raise ValueError('Incomplete load coverage or reused row')
        token=self.order[2]
        if mode in ('known_mass','both'):
            target=task['targets']['completion']['load_groups'][token]['mass_kg']
            task['inputs']['load_groups'][token]['mass_kg']={'value':target['value'],'observed_mask':1}
            target['loss_mask']=0
        if mode in ('known_joints','both'):
            target=task['targets']['completion']['scene']['joint_offset_deg']
            mask=[1,0,1,0,1,0]
            task['inputs']['scene']['joint_offset_deg']={'value':[v if m else None for v,m in zip(target['value'],mask)],'observed_mask':mask}
            target['loss_mask']=[1-m for m in mask]
        rows=self.task['metadata']['records']['support']
        audit=dict(poses=npose,records=budget,distinct_mass_count=len(hist),
                   mass_record_counts=sorted(hist.values()),support_sha256=digest([rows[i]['sample_id'] for i in ids]),
                   query_sha256=self.query_hash,exposed_group=token if mode in ('both','known_mass') else None)
        return task,audit

