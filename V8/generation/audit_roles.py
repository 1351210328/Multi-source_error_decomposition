"""Verify a fresh installation exactly once before issuing its role-specific training contract."""
import csv, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from audit_dataset import one,sha
from physical_retry import effective
from native_validation_summary import main as native_summary

H=Path(__file__).resolve().parent
P=H.parent/'protocol'
def read(p):return json.loads(p.read_bytes())
def write(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+'\n');t.replace(p)
def write_lines(p,rows):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in rows));tmp.replace(p)
def checked(r):
    r=effective(r)
    report=one(r);sid=r['scene_id']
    receipt=read(H/'receipts'/(sid+'.json'));meta=read(H/'scenes'/(sid+'.json'))
    native=receipt['native'];col=receipt['independent_collision']
    assert (meta['seed'],meta['noise_seed'],meta['repeat_seed'],meta['total_error_calibration']['target_seed'])==tuple(r[k+'_seed'] for k in ['scene','noise','repeat','target'])
    assert meta['physical_instance_id']==sid and meta['physical_spec_sha256']==r['physical_spec_sha256']
    assert receipt['frame']=='world' and native['native_replay']==1000 and native['independent_counterfactual_conditions']==10
    assert col['status']=='accepted' and col['nominal_checks']==200 and col['actual_checks']==1000 and col['nominal_collisions']==0 and col['actual_collisions']==0
    assert meta['native_api_checks'] and meta['native_api_calls']
    # Every exported table row must map to exactly its freshly generated numerical observation.
    with np.load(H/'arrays'/(sid+'.npz')) as a:
        pose=a['row_pose'];mass=a['row_mass'];repeat=a['row_repeat'];n=len(pose)
        xyz=a['observed_position_mm'];q=a['q_cmd_deg'];levels=a['masses_kg'];reps=a['repeats']
        assert np.isfinite(xyz).all() and np.isfinite(a['source_position_mm']).all() and np.isfinite(a['source_orientation_deg']).all()
        with (H/'data'/(sid+'.csv')).open() as f:
            reader=csv.reader(f);header=next(reader)
            key=[header.index(z) for z in ('sample_id','scene_id','robot_model','pose_id','repeat_id','repeat_count','payload_mass_kg')]
            col_xyz=[header.index('tcp_position_actual_'+k+'_mm') for k in 'xyz']
            col_q=[header.index('joint_angle_ideal_'+str(i+1)+'_deg') for i in range(6)]
            seen=0;v=[];command=[];masses=[]
            for i,values in enumerate(reader):
                pi=int(pose[i]);mi=int(mass[i]);ri=int(repeat[i])+1
                expected=f'p{pi+1:03d}'
                prefix=f'{sid}_{expected}_m{mi}_r{ri}'
                identity=[values[ix] for ix in key]
                assert identity[:6]==[prefix,sid,r['model'],expected,str(ri),str(int(reps[pi]))]
                v.append([float(values[c]) for c in col_xyz]);command.append([float(values[c]) for c in col_q])
                masses.append(float(identity[6]));seen+=1
        assert seen==n==report['rows']
        assert np.allclose(v,xyz,rtol=1e-10,atol=1e-8) and np.allclose(command,q[pose],rtol=1e-10,atol=1e-8) and np.allclose(masses,levels[mass],rtol=1e-10,atol=1e-8)
    report['effective_scene_seed']=r['scene_seed']
    report['native_physical_retry_attempt']=r.get('physical_retry_attempt',0)
    report['verified_csv_records']=n
    report['native_replays']=native['native_replay']
    return report

def main():
    plan=[json.loads(x) for x in (H/'plan.jsonl').read_text().splitlines()]
    D=H/'checks';D.mkdir(exist_ok=True)
    expected={r['scene_id']:r for r in plan};assert len(expected)==4300
    roles={k:[r for r in plan if r['role']==k] for k in ['train','development','calibration','test','heldout_model']}
    assert [len(rows) for rows in roles.values()]==[2590,370,370,370,600]
    done={p.stem:read(p) for p in D.glob('*.json')}
    assert set(done)<=set(expected)
    for sid,old in done.items():
        if 'effective_scene_seed' not in old:
            selected=effective(expected[sid])
            assert selected['scene_seed']==read(H/'scenes'/(sid+'.json'))['seed']
            old.update(effective_scene_seed=selected['scene_seed'],native_physical_retry_attempt=selected.get('physical_retry_attempt',0))
            write(D/(sid+'.json'),old)
    ready=set()
    with ProcessPoolExecutor(4) as pool:
        while len(ready)<len(roles):
            current={e.stem for e in (H/'receipts').glob('*.json')}
            assert current<=set(expected)
            waiting=sorted(current-set(done))
            jobs=[expected[sid] for sid in waiting]
            for rec in pool.map(checked,jobs,chunksize=2):
                write(D/(rec['scene_id']+'.json'),rec);done[rec['scene_id']]=rec
            for role,specs in roles.items():
                if role in ready or not all(r['scene_id'] in done for r in specs):continue
                rows=[done[r['scene_id']] for r in specs]
                out=H/('accepted_'+role+'.jsonl');write_lines(out,rows)
                report={'role':role,'installations':len(rows),'models':sorted({r['model'] for r in rows}),'rows':sum(r['rows'] for r in rows),
                    'native_replays':sum(r['native_replays'] for r in rows),'csv_verified':sum(r['verified_csv_records'] for r in rows),
                    'max_position_closure_mm':max(r['max_pos_closure_mm'] for r in rows),'max_orientation_closure_deg':max(r['max_angle_closure_deg'] for r in rows),
                    'role_manifest':out.name,'role_manifest_sha256':sha(out),'plan_sha256':sha(H/'plan.jsonl'),'audit_script_sha256':sha(Path(__file__)),'data_checks_sha256':sha(H/'audit_dataset.py')}
                write(H/(role+'_VERIFIED.json'),report);ready.add(role);print('VERIFIED',role,len(rows),report['rows'],flush=True)
            if len(ready)<len(roles):time.sleep(10)
    rows=[done[r['scene_id']] for r in plan];write_lines(H/'accepted.jsonl',rows)
    by={k:read(H/(k+'_VERIFIED.json')) for k in roles};assert len(set(by['train']['models'])&set(by['heldout_model']['models']))==0
    summary=dict(models=43,physical_scenes=4300,rows=sum(x['rows'] for x in rows),accepted_manifest_sha256=sha(H/'accepted.jsonl'),
        roles={k:dict(scenes=x['installations'],rows=x['rows']) for k,x in by.items()},models_by_role={k:x['models'] for k,x in by.items()},
        plan_sha256=sha(H/'plan.jsonl'),native_generator_files={f.name:sha(f) for f in sorted((H/'native').glob('*')) if f.is_file()},
        all_world_only=True,all_4300_newly_sampled=True,max_world_closure_mm=max(r['max_pos_closure_mm'] for r in rows),max_angle_closure_deg=max(r['max_angle_closure_deg'] for r in rows),
        role_verification={k:sha(H/(k+'_VERIFIED.json')) for k in roles},asset_lock_sha256=sha(P/'generation_assets.json'),verified_csv_records=sum(r['verified_csv_records'] for r in rows))
    write(H/'audit.json',summary);native_summary()
    print('COMPLETE',summary['rows'],flush=True)
if __name__=='__main__':main()
