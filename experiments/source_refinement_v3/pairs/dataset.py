"""Access exact native paired interventions; public inputs and simulator-only targets are separate."""
import copy, hashlib, json, os, sys
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent; STAGE=HERE.parent; ROOT=STAGE.parents[1]
NATIVE=HERE/'native'; PROD=ROOT/'production'
sys.path.insert(0,str(PROD))
from fast_scene import load_scene
from task_frame_adapter import adapt_task
def read(p):return json.loads(Path(p).read_bytes())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@lru_cache(maxsize=1)
def tables():
    d=read(HERE/'design.json')
    return {r['parent']:r for r in d['roles']},{r['physical_instance_id']:r for r in d['stimuli']}
def blind_gate():
    p=STAGE/'selection/locked.json'
    if not p.is_file():raise PermissionError('Final independent native interventions require a frozen selection')
    d=read(p)
    if d.get('allow_blind') is not True or not d.get('candidate') or not d.get('code_dir'):raise PermissionError('Insufficient release authority')
    def resolve(k):
        obj=Path(d[k]);found=next((r/obj for r in (ROOT,STAGE) if (r/obj).exists()),None)
        if found is None or not found.resolve().is_relative_to(ROOT):raise ValueError('External/missing release asset')
        return found
    if digest(resolve('checkpoint'))!=d['checkpoint_sha256'] or not resolve('code_dir').is_dir():
        raise PermissionError('Mismatching frozen artifact')
    try:
        from .blind_release import release
    except ImportError:
        from blind_release import release
    return release(STAGE, resolve('code_dir'), d, p)

def list_pairs(split,ready_only=False,mode='native'):
    if split not in ('train','development','blind'):raise ValueError(split)
    parents,vs=tables()
    if mode=='mass':
        return [dict(parent=k,variant='mass',role=split,mechanism='mass',model=p['model'],brand=p['brand'],strength=None)
                for k,p in parents.items() if p['role']==split and (not ready_only or (Path(p['root'])/'receipts'/(k+'.json')).exists())]
    if mode!='native':raise ValueError(mode)
    return [dict(parent=x['paired_parent_id'],variant=k,role=split,model=x['model_key'],brand=x['brand'],strength=x['strength'],mechanism=x['mechanism'])
        for k,x in vs.items() if x['role']==split and (not ready_only or (NATIVE/'receipts'/(k+'.json')).exists())]
def raw_sample(sc,parent,n_support,n_query,seed,episode,profile,support_poses):
    cfg,*other=sc.raw
    t=sc.official.make_task((dict(cfg,scene_id=parent),*other),sc.groups,sc.split,seed,n_support,n_query,episode,profile,.5,support_poses=support_poses)
    t['metadata'].update(scene_id=sc.scene,paired_sampling_parent_id=parent)
    t['metadata']['task_id']=t['metadata']['task_id'].replace(parent,sc.scene,1)
    return t
def _mass(sc,raw,index):
    t=copy.deepcopy(raw);rows=sc.raw[2];pool=sc.raw[3];loads=sorted(sc.raw[4])
    tokens={float(rows[r['source_row_0based']]['payload_mass_kg']):z['load_group'] for side in ('support','query') for r,z in zip(t['metadata']['records'][side],t['inputs'][side])}
    if loads[index] not in tokens:raise KeyError(loads[index])
    for j,r in enumerate(t['metadata']['records']['query']):
        orig=r['source_row_0based'];rep=rows.repeat[orig];i=pool[r['pose_id']][loads[index]][rep];row=rows[i]
        r.update(source_row_0based=i,sample_id=row['sample_id'])
        t['inputs']['query'][j]=sc.official.row_input(row,tokens[loads[index]],False)
        t['targets']['query'][j]=sc.official.row_target(row)
    sc.official.validate_task(t)
    return t
def load_pair(parent,variant,*,frame='scene',profile='mixed',n_support=16,n_query=24,seed=103,support_poses=None,episode=0):
    parents,vs=tables();p=parents[parent];role=p['role']
    if role=='blind':blind_gate()
    if variant!='mass' and (variant not in vs or vs[variant]['paired_parent_id']!=parent):raise KeyError('Unknown parent/variant')
    root=Path(p['root']);sa=load_scene(parent,frame,root=root)
    if sa.split!=('test' if role=='blind' else role):raise ValueError('Invalid partition')
    poses=n_support if support_poses is None else support_poses
    def sample(sc,offset=0):
        return raw_sample(sc,parent,n_support,n_query,seed,episode+offset,profile,poses)
    if variant=='mass':
        bindex=1+int(hashlib.sha256((parent+str(seed)).encode()).hexdigest()[:8],16)%4
        for offset in range(30):
            raw=sample(sa,offset)
            try:a,b=_mass(sa,raw,0),_mass(sa,raw,bindex);break
            except KeyError:
                if offset==29:raise
        a,b=(adapt_task(x,frame,root=root) for x in (a,b))
        meta=dict(mechanism='mass',mass_indices=[0,bindex],sample_offset=offset,role=role,strength=None)
    else:
        v=vs[variant]
        sb=load_scene(variant,frame,root=NATIVE)
        if sb.split!=sa.split:raise ValueError('Role crossed physical parents')
        a=adapt_task(sample(sa),frame,root=root);b=adapt_task(sample(sb),frame,root=NATIVE)
        for side in ('support','query'):
            x,y=(t['metadata']['records'][side] for t in (a,b))
            if [r['source_row_0based'] for r in x]!=[r['source_row_0based'] for r in y]:raise ValueError('Missing row pairing')
            if [r['load_group'] for r in a['inputs'][side]]!=[r['load_group'] for r in b['inputs'][side]]:raise ValueError('Unpaired load association')
        meta=dict(mechanism=v['mechanism'],strength=v['strength'],role=role)
    for ax,bx in zip(a['inputs']['query'],b['inputs']['query']):
        if list(ax['command_joint_deg'])!=list(bx['command_joint_deg']):raise ValueError('Mismatched public commanded query')
    identity=json.dumps([parent,variant,frame,profile,seed,n_support,poses,n_query,episode],separators=(',',':'))
    meta.update(parent=parent,variant=variant,model=p['model'],brand=p['brand'],frame=frame,profile=profile,seed=seed)
    return dict(episode_id='paired_v3_'+hashlib.sha256(identity.encode()).hexdigest(),a=a,b=b,metadata=meta)
def pair_tasks(split,*,ready_only=True,mode='native',**kwargs):
    for item in list_pairs(split,ready_only=ready_only,mode=mode):
        yield load_pair(item['parent'],item['variant'],**kwargs)


def split_complete(role):
    """Full native acceptance/rejection was determined before fitting or evaluating this role."""
    path=HERE/'audit'/('closed_'+role+'.json')
    if not path.exists():return False
    item=read(path)
    return item['role']==role and item['closed'] and item['design_sha256']==digest(HERE/'design.json')
