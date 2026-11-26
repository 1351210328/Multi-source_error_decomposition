"""Immutable supplemental worlds: source interventions, field factorial and world/LINK metrology controls."""
from collections import defaultdict
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation
from V8.training.bridge import make_scene,subsets,episode,stable,BUDGETS
from .variants import source_off,alternate_field
V=Path(__file__).resolve().parents[1]
MASKS=('position_only','scene_hidden','mixed','full')
SITE_MASKS=('position_only','scene_hidden','mixed','full','orientation_hidden','load_hidden','onsite_known','onsite_groups')
KINDS={'studies':('nominal','spectral','off0','off1','off2','off3'),'external_m800':('nominal',),'challenges':('nominal','off0','off1','off2','off3','world_cmd','world_common','link_cmd','link_common')}
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):return [json.loads(l) for l in path.read_text().splitlines()]
def panel(name):
    if name!='studies':return rows(V/name/'plan.jsonl')
    g=defaultdict(list);plan=rows(V/'generation/plan.jsonl')
    trained={r['model'] for r in plan if r['role']=='train'}
    for r in plan:
        if r['role'] in ('test','heldout_model'):g[r['model']].append(r)
    assert len(g)==43 and len(trained)==37 and all((r['model'] in trained)==(r['role']=='test') for c in g.values() for r in c)
    return [r for m in sorted(g) for r in sorted(g[m],key=lambda x:x['scene_id'])[:2]]
def masks(name):return SITE_MASKS if name=='challenges' else MASKS if name=='studies' else ('position_only',)
def perturbation(a,sc,model,sid,key):
    p=a['target_position_mm'];reach=model['reach_reference_mm']
    rng=np.random.default_rng(stable('V8-independent-reference-v1',sid,key))
    if key=='link':
        j=int(rng.integers(1,5));f=sc['geom']['link_frames'][:,j].numpy();o=sc['geom']['origins'][:,j].numpy()
        axis=rng.normal(size=3);axis/=np.linalg.norm(axis)
        return Rotation.from_rotvec(np.deg2rad(.15)*(f@axis)).apply(p-o)-(p-o)
    M=rng.normal(size=(3,3));M+=M.T.copy();M/=np.linalg.norm(M)
    A=rng.normal(size=(3,3));A/=np.linalg.norm(A);phase=rng.uniform(-np.pi,np.pi,3)
    x=p/reach;d=x@M+.18*np.sin(3*x@A+phase);d-=d.mean(0)
    return d*rng.uniform(.25,1.5)/max(np.sqrt(np.square(d).sum(1).mean()),1e-12)
def scene_bank(name,r):
    root=V/'generation' if name=='studies' else V/name/'generated'
    sid=r['scene_id'];m=read(root/'scenes'/f'{sid}.json');robot=read(root/'models'/f'{r["model"]}.json')
    with np.load(root/'arrays'/f'{sid}.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
    sc=make_scene(a,m,robot);d={'nominal':sc}
    if name!='external_m800':
        for j in range(4):
            b,mt=source_off(a,m,j);assert abs(b['source_position_mm'][:,:,j]).max()<1e-8 and abs(b['source_orientation_deg'][:,:,j]).max()<1e-8
            d[f'off{j}']=make_scene(b,mt,robot)
    if name=='studies':
        b,mt=alternate_field(a,m,robot,sid)
        assert np.array_equal(a['source_position_mm'][:,:,:3],b['source_position_mm'][:,:,:3])
        np.testing.assert_allclose((a['source_position_mm'][:,:,3]**2).mean((0,1)),(b['source_position_mm'][:,:,3]**2).mean((0,1)),rtol=1e-12)
        d['spectral']=make_scene(b,mt,robot)
    if name=='challenges':
        for method in ('world','link'):
            dx=perturbation(a,sc,robot,sid,method)
            for offset in ('cmd','common'):
                b=dict(a);b['target_position_mm']=a['target_position_mm']+dx
                if offset=='cmd':
                    b['source_position_mm']=a['source_position_mm'].copy();b['source_position_mm'][:,:,3]-=dx[:,None,:]
                else:b['observed_position_mm']=a['observed_position_mm']+dx[a['row_pose']]
                d[method+'_'+offset]=make_scene(b,m,robot)
    for s in d.values():
        assert np.array_equal(sc['pose'],s['pose']) and np.array_equal(sc['mass'],s['mass'])
    return d
def pack(scene,s,q,pr,seed):
    p,y=episode(scene,s,q,'scene_hidden' if pr.startswith('onsite_') else pr,seed)
    if pr.startswith('onsite_'):
        p['angle_mask'].zero_();p['observed'][:,3:]=0
        if pr=='onsite_groups':
            for side in ('support','query'):
                for k in ('kg','kg_mask','com','com_mask'):p[side][k].zero_()
    return p,y.numpy()

