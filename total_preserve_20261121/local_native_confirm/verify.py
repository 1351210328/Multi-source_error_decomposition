"""Independent data-integrity checks; no model is loaded and source predictions are never scored."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json, os
import numpy as np

H=Path(__file__).resolve().parent
G=H.parents[1]/'rebuild_v7_20261121'/'generation'
read=lambda path:json.loads(path.read_bytes())
def lines(path):return [json.loads(x) for x in path.read_bytes().splitlines()]
def sha(path):return sha256(path.read_bytes()).hexdigest()
def save(name,v):
    path=H/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def main():
    config=read(H/'DESIGN.json')
    plan=lines(H/'plan.jsonl');eff=lines(H/'effective_plan.jsonl')
    assert len(plan)==len(eff)==12
    for f,v in config['files'].items():assert sha(H/f)==v,f
    for earlier in (G/'plan.jsonl',H.with_name('local_native')/'plan.jsonl',H.with_name('local_native')/'effective_plan.jsonl'):
        old=lines(earlier)
        for k in ('scene_id','physical_instance_id','scene_seed','noise_seed','repeat_seed','target_seed'):
            previous={r[k] for r in old if k in r}
            assert previous.isdisjoint(r[k] for r in plan), (earlier,k)
            assert previous.isdisjoint(r[k] for r in eff), (earlier,k)
    assert all(r['role']=='test' for r in eff)
    by_model=dict(Counter(r['model'] for r in eff));assert len(by_model)==6 and set(by_model.values())=={2}
    original={r['scene_id']:r for r in plan}
    results=[];recoveries=[]
    for r in eff:
        sid=r['scene_id'];base=original[sid]
        assert all(r[k]==base[k] for k in ('scene_id','physical_instance_id','model','target_seed','noise_seed','repeat_seed'))
        if r['scene_seed']!=base['scene_seed']:
            a=r['native_physical_attempt']
            assert int(sha256(f"pose-admissibility-only|{base['scene_seed']}|retry{a}".encode()).hexdigest()[:15],16)==r['scene_seed']
            files=[H/'rejections'/(sid+f'_attempt{i}.json') for i in range(a)]
            recoveries.append(dict(scene_id=sid,attempts=a,reasons=[read(f)['exception'] for f in files],hashes=[sha(f) for f in files]))
        rp=H/'receipts'/(sid+'.json');rec=read(rp)
        assert rp.stat().st_mtime_ns>(H/'DESIGN.json').stat().st_mtime_ns
        assert rec['scene_id']==sid and rec['role']=='test' and rec['model']==r['model']
        assert rec['source_method']=='native_isaac_physx_and_translation_covariance' and rec['frame']=='world'
        assert rec['native']['native_replay']==1000 and rec['native']['independent_counterfactual_conditions']==10
        col=rec['independent_collision']
        assert col['status']=='accepted' and col['nominal_checks']==200 and col['actual_checks']==1000
        assert col['nominal_collisions']==col['actual_collisions']==0
        for k,v in rec['sha256'].items():assert v==sha(H/k),k
        meta=read(H/'scenes'/(sid+'.json'))
        assert (meta['seed'],meta['noise_seed'],meta['repeat_seed'])==(r['scene_seed'],r['noise_seed'],r['repeat_seed'])
        assert meta['nominal_base_position_scene_mm']==[0,0,0] and meta['nominal_base_quaternion_wxyz']==[1,0,0,0]
        assert 'installation_euler_scene_deg' not in meta and 'installation_rotation_wxyz' not in meta
        with np.load(H/'arrays'/(sid+'.npz')) as z:
            q=z['q_cmd_deg'];spec=meta['pose_sampling']
            assert q.shape==(200,6) and len(np.unique(q,axis=0))==200 and np.all(q.std(0)>1)
            assert np.max(np.abs(q-np.asarray(spec['anchor_deg']))-np.asarray(spec['halfwidth_deg']))<1e-4
            pose,mass,repeat=[z[k] for k in ('row_pose','row_mass','row_repeat')]
            n=len(pose);assert n==rec['rows'] and len(np.unique(np.c_[pose,mass,repeat],axis=0))==n
            np.testing.assert_array_equal(np.bincount(5*pose.astype(int)+mass).reshape(200,5),np.tile(z['repeats'][:,None],(1,5)))
            assert set(np.unique(z['repeats'])).issubset({1,2,3})
            pos=z['counterfactual_position_mm'];ori=z['counterfactual_rotvec_deg']
            assert pos.shape==(200,5,8,3) and ori.shape==pos.shape
            pcl=np.abs(z['source_position_mm'][:,:,:3].sum(2)-(pos[:,:,7]-pos[:,:,0])).max()
            acl=np.abs(z['source_orientation_deg'][:,:,:3].sum(2)-ori[:,:,7]).max()
            assert pcl<1e-7 and acl<1e-7 and (z['source_orientation_deg'][:,:,0]==0.).all()
            assert z['observed_position_mm'].shape==(n,3) and np.isfinite(z['observed_position_mm']).all()
        results.append(dict(scene_id=sid,model=r['model'],rows=n,position_closure_mm=float(pcl),orientation_closure_deg=float(acl),receipt_sha256=sha(rp),native_replays=1000,independent_counterfactual_conditions=10))
    out=dict(test_only=True,fitted_or_scored_models=0,models=by_model,installations=len(results),rows=sum(x['rows'] for x in results),
        native_pose_mass_replays=12000,world_only=True,independent_counterfactual_conditions=120,nominal_collision_checks=2400,actual_collision_checks=12000,
        collisions=0,max_position_closure_mm=max(x['position_closure_mm'] for x in results),max_orientation_closure_deg=max(x['orientation_closure_deg'] for x in results),
        recoveries=recoveries,receipts=results,files={k:sha(H/k) for k in ('plan.jsonl','DESIGN.json','effective_plan.jsonl','verify.py','launch.sh','admissible.py','logs/admissibility.log')})
    save('COMPLETE.json',out)
    signed=dict(out, complete_sha256=sha(H/'COMPLETE.json'), sealed_reader_sha256=sha(H/'sealed_cases.py'))
    save('VERIFIED.json',signed)
    print(json.dumps({k:v for k,v in out.items() if k not in ('receipts','files')},indent=2))
if __name__=='__main__':main()
