"""Audit all newly generated physical examples; prior corpora are never read."""
import hashlib,json,os
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def one(row):
    sid=row['scene_id'];p=H/'receipts'/(sid+'.json');rec=json.loads(p.read_bytes())
    assert (rec['scene_id'],rec['model'],rec['role'])==(sid,row['model'],row['role'])
    if not all(sha(H/f)==digest for f,digest in rec['sha256'].items()):raise ValueError('Corrupt files: '+sid)
    cfg=json.loads((H/'scenes'/(sid+'.json')).read_bytes())
    assert cfg['nominal_base_position_scene_mm']==[0,0,0] and cfg['nominal_base_quaternion_wxyz']==[1,0,0,0]
    assert cfg['scene_frame']['floor_world_z_m']==-0.65
    with (H/'data'/(sid+'.csv')).open() as st:
        fields=st.readline()
    assert 'installation_euler' not in fields and 'installation_rotation' not in fields
    assert not any(k in cfg for k in ('installation_euler_scene_deg','installation_rotation_wxyz'))
    with np.load(H/'arrays'/(sid+'.npz')) as z:
        t=z['target_position_mm'];s=z['source_position_mm'];r=z['repeats'];pidx=z['row_pose'];midx=z['row_mass'];rep=z['row_repeat']
        n=int(5*r.sum())
        assert n==len(z['observed_position_mm'])==rec['rows']==cfg['rows']
        assert r.shape==(200,) and 1<=r.min()<=r.max()<=3 and np.unique(z['q_cmd_deg'],axis=0).shape[0]==200
        assert len({(p,m,k) for p,m,k in zip(pidx,midx,rep)})==n
        assert np.array_equal(np.bincount(5*pidx+midx,minlength=1000).reshape(200,5),np.broadcast_to(r[:,None],(200,5)))
        assert np.allclose(z['observed_quat_wxyz'],z['actual_quat_wxyz'][pidx,midx])
        c=z['counterfactual_position_mm'];cr=z['counterfactual_rotvec_deg']
        closure=float(np.max(np.abs(c[:,:,7]-t[:,None,:]-s[:,:,:3].sum(2))))
        ang=float(np.max(np.abs(cr[:,:,7]-z['source_orientation_deg'].sum(2))))
        assert closure<1e-8 and ang<1e-8 and np.max(abs(z['source_orientation_deg'][:,:,0]))==0
        assert np.linalg.eigvalsh(z['unknown_cov_mm2']).min()>0
        assert np.max(np.abs(s[:,:,0]-cfg['installation_translation_scene_mm']))<1e-8
    return {'scene_id':sid,'model':row['model'],'role':row['role'],'rows':n,'receipt_sha256':sha(p),'max_pos_closure_mm':closure,'max_angle_closure_deg':ang}
def main():
    specs=[json.loads(l) for l in (H/'plan.jsonl').read_text().splitlines()]
    receipt_files=list((H/'receipts').glob('*.json'))
    if len(receipt_files)!=len(specs):raise RuntimeError('Incomplete receipt set')
    predecessor=H.parents[1]/'snapshots/V7_adopted_20261121/COMPLETE.json'
    if min(p.stat().st_mtime_ns for p in receipt_files)<=predecessor.stat().st_mtime_ns:
        raise RuntimeError('Detected a generated scene dated before the archived V7 was sealed')
    if list((H/'errors').glob('*.json')):raise RuntimeError('Unresolved errors')
    with ProcessPoolExecutor(18) as pool:rows=list(pool.map(one,specs,chunksize=3))
    byrole=defaultdict(Counter);models=defaultdict(set)
    for r in rows:
        byrole[r['role']]['scenes']+=1;byrole[r['role']]['rows']+=r['rows'];models[r['role']].add(r['model'])
    assert not (models['train']&models['heldout_model']) and len(models['train'])==37 and len(models['heldout_model'])==6
    manifest=H/'accepted.jsonl';tmp=manifest.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows));tmp.replace(manifest)
    report={'models':len(set.union(*models.values())),'physical_scenes':len(rows),'rows':sum(r['rows'] for r in rows),'accepted_manifest_sha256':sha(manifest),'roles':byrole,'models_by_role':{k:sorted(v) for k,v in models.items()},'plan_sha256':sha(H/'plan.jsonl'),'native_generator_files':{p.name:sha(p) for p in sorted((H/'native').glob('*')) if p.is_file()},'all_world_only':True,'all_4300_newly_sampled':len(rows)==4300,'max_world_closure_mm':max(r['max_pos_closure_mm'] for r in rows),'max_angle_closure_deg':max(r['max_angle_closure_deg'] for r in rows)}
    path=H/'audit.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(path)
    print('ACCEPTED',len(rows),report['rows'],sha(path))
if __name__=='__main__':main()

