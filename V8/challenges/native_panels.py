"""Monitor only registered V8 supplemental data, verify physics acceptance, and deterministically recover inadmissible initial draws."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent
V=H.parent
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def items(f):return [json.loads(l) for l in f.read_text().splitlines()]
def dump(f,x):
    p=f.with_name(f.name+'.tmp');p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');p.replace(f)
def lines(f,rows):
    p=f.with_name(f.name+'.tmp');p.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows));p.replace(f)
def run(root,action,tag,plan):
    with (root/'logs'/(tag+'.log')).open('w') as log:
        subprocess.run(['bash',str(H/'native_worker.sh'),str(root),action,str(plan)],stdout=log,stderr=subprocess.STDOUT,check=True)
def audited(root):
    plan=items(root/'effective_plan.jsonl');spec=read(root/'DESIGN.json');fresh=items(root/'plan.jsonl');g=root/'generated'
    base=items(V/'generation/plan.jsonl');expected=set(spec['arm_ids'])
    if root.name=='external_m800':
        assert expected.isdisjoint({v['model'] for v in base})
        check=read(root/'qualification/PASSED.json');assert check['native_cooked_shapes']==7 and check['all_link_kinematics_poses']>=24
    assert set(Counter(r['model'] for r in plan).values())=={spec['sites_per_arm']} and set(r['model'] for r in plan)==expected
    for k in ('scene_id','scene_seed','noise_seed','repeat_seed','target_seed'):
        unique={s[k] for s in plan};assert len(unique)==len(plan) and unique.isdisjoint(r[k] for r in base)
    records=[]
    for src,r in zip(fresh,plan):
        sid=r['scene_id'];p=g/'receipts'/(sid+'.json');receipt=read(p)
        assert all(src[k]==r[k] for k in ('scene_id','noise_seed','target_seed','repeat_seed','model'))
        assert p.stat().st_mtime_ns>(root/'DESIGN.json').stat().st_mtime_ns
        assert receipt['frame']=='world' and receipt['role']=='test' and receipt['model']==r['model']
        assert receipt['native']['native_replay']==1000 and receipt['native']['independent_counterfactual_conditions']==10
        col=receipt['independent_collision'];assert col['nominal_checks']==200 and col['actual_checks']==1000 and col['nominal_collisions']==col['actual_collisions']==0
        for k,v in receipt['sha256'].items():assert v==sha(g/k)
        with np.load(g/'arrays'/(sid+'.npz'),allow_pickle=False) as z:
            num=len(z['row_pose']);assert num==receipt['rows'] and z['q_cmd_deg'].shape==(200,6)
            assert len(set(zip(z['row_pose'],z['row_mass'],z['row_repeat'])))==num
            assert len(z['masses_kg'])==5 and np.all((z['repeats']>=1)&(z['repeats']<=3))
            pos=float(abs(z['source_position_mm'][:,:,:3].sum(2)-(z['counterfactual_position_mm'][:,:,7]-z['counterfactual_position_mm'][:,:,0])).max())
            ori=float(abs(z['source_orientation_deg'].sum(2)-z['counterfactual_rotvec_deg'][:,:,7]).max())
            assert max(pos,ori)<1e-7 and not z['source_orientation_deg'][:,:,0].any()
        records.append(dict(scene=sid,rows=num,model=r['model'],pos_closure=pos,ori_closure=ori,receipt_sha=sha(p)))
    paths=[root/f for f in ('plan.jsonl','effective_plan.jsonl','DESIGN.json')]+list((root/'native').glob('*.py'))+[root/'native/registry.json',Path(__file__),H/'register.py',H/'native_worker.sh']
    dump(root/'DATA_VERIFIED.json',dict(installations=len(plan),rows=sum(r['rows'] for r in records),new_native_replays=1000*len(plan),independent_counterfactual_conditions=10*len(plan),nominal_collision_checks=200*len(plan),actual_collision_checks=1000*len(plan),records=records,hashes={str(s.relative_to(V)):sha(s) for s in paths}))
def recover(root,initial_done):
    plan=items(root/'plan.jsonl');eff={x['scene_id']:dict(x) for x in plan};side=root/'generated'
    if (root/'effective_plan.jsonl').is_file():eff={x['scene_id']:x for x in items(root/'effective_plan.jsonl')}
    for attempt in range(7):
        missing=[v for v in plan if not (side/'receipts'/(v['scene_id']+'.json')).is_file()]
        if not missing:break
        todo=[];bad=root/'rejections';bad.mkdir(exist_ok=True)
        for v in missing:
            sid=v['scene_id'];e=side/'errors'/(sid+'.json')
            if e.is_file():
                failure=read(e)
                if not any(x in failure['exception'].lower() for x in ('joint limit','admissib','overlap','calibrat','physical','magnitude','parameter gain','unreasonable','converge')):
                    raise RuntimeError('Unclassified native exception: '+str(failure))
                rank=1+eff[sid].get('physical_retry',0);e.rename(bad/f'{sid}_{rank}.json')
                newseed=int(hashlib.sha256(f"V8-physical-rejection|{v['scene_seed']}|{rank}".encode()).hexdigest()[:15],16)
                eff[sid].update(scene_seed=newseed,physical_retry=rank)
            todo.append(eff[sid])
        nxt=root/f'jobs_{attempt}.jsonl';lines(nxt,todo);lines(root/'effective_plan.jsonl',list(eff.values()));run(root,'generate',f'native_attempt{attempt}',nxt)
    if not all((side/'receipts'/(v['scene_id']+'.json')).exists() for v in plan):raise RuntimeError('Unresolved native scenes')
    lines(root/'effective_plan.jsonl',list(eff.values()));audited(root)
def main():
    a=argparse.ArgumentParser();a.add_argument('--initial-pid',type=int);args=a.parse_args()
    if args.initial_pid:
        cmd=Path(f'/proc/{args.initial_pid}/cmdline')
        while cmd.exists() and cmd.read_bytes():
            time.sleep(5)
    recover(H,True);m=V/'external_m800'
    if not (m/'qualification/PASSED.json').exists():run(m,'qualify','v8_native_qualification',m/'plan.jsonl')
    assert (m/'qualification/PASSED.json').is_file()
    recover(m,False)
    print('V8 native challenge panels accepted',flush=True)
if __name__=='__main__':main()

