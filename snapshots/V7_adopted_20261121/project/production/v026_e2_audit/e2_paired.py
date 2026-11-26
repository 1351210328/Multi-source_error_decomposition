"""Draw identical support/query rows and mask decisions for a baseline and its three E2 interventions."""
import json
from pathlib import Path
from fast_scene import load_scene
from task_frame_adapter import adapt_task

def load_paired_tasks(parent_id,partition,*,frame='actual_base',n_support=16,n_query=8,
                      seed=20261117,episode=0,profile='position_only',missing_rate=.5,support_poses=None,production_root=None):
    """partition='development' uses developer cohorts. partition='test' reads the locked complete-pair index."""
    if partition not in ('development','test'):raise ValueError('E2 requires development or explicitly locked final-test partition')
    root=Path(production_root) if production_root is not None else Path(__file__).resolve().parent
    if root.name=='v026_e2_audit':root=root.parent
    e2=root/'e2_v1'
    index=e2/('development_paired.jsonl' if partition=='development' else 'test_locked_paired.jsonl')
    record=next((json.loads(s) for s in index.read_text().splitlines() if json.loads(s)['paired_parent_id']==parent_id),None)
    if record is None:raise KeyError('This parent is outside the requested complete paired partition')
    entries=[('baseline',root/'strict_v1',parent_id)]+[(r['mechanism'],e2,r['id']) for r in record['interventions']]
    tasks={};reference=None
    for name,data,fid in entries:
        sc=load_scene(fid,frame,root=data)
        if sc.split!=partition:raise ValueError('Parent/variant split differs')
        cfg,*other=sc.raw
        sampling_cfg=dict(cfg,scene_id=parent_id)
        task=sc.official.make_task((sampling_cfg,*other),sc.groups,sc.split,seed,n_support,n_query,episode,profile,missing_rate,support_poses=support_poses)
        metadata=task['metadata'];metadata['scene_id']=fid;metadata['task_id']=metadata['task_id'].replace(parent_id,fid,1)
        metadata['paired_sampling_parent_id']=parent_id
        task=adapt_task(task,frame,root=data)
        align={side:[r['source_row_0based'] for r in metadata['records'][side]] for side in ('support','query')}
        align['support_load_groups']=[r['load_group'] for r in task['inputs']['support']]
        align['query_load_groups']=[r['load_group'] for r in task['inputs']['query']]
        if reference is None:reference=align
        elif align!=reference:raise ValueError('Support/query row or load-token pairing failed')
        tasks[name]=task
    return tasks
