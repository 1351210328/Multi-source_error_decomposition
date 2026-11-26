"""Re-screen all 200 nominal and all 1000 noisy-system mechanical final states per physical scene."""
import collections,datetime,hashlib,json,os,sys,time,traceback
from pathlib import Path
import numpy as np
from hulls import ConvexChecks,ROOT
sys.path.insert(0,str(ROOT))
from fast_scene import load_scene,read

def store(path,obj):
    temp=path.with_name(f'.{path.name}.{os.getpid()}.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(temp,path)
def screen(item,collision,asset_hash):
    fid=item['dataset']['scene_id'];model=item['dataset']['robot_model']
    scene=load_scene(fid,root=ROOT)
    cfg,_,rows,_,_=scene.raw
    commands=[rows.cols[f'joint_angle_ideal_{j}_deg'] for j in range(1,7)]
    actuals=[rows.cols[f'joint_angle_actual_{j}_deg'] for j in range(1,7)]
    first=rows.repeat==0;nominal=first&(rows.mass==0)
    nominal_q=np.deg2rad(rows.data[nominal][:,commands]);final_q=np.deg2rad(rows.data[first][:,actuals])
    if len(nominal_q)!=200 or len(final_q)!=1000:raise ValueError('Wrong physical-condition count')
    hits=collision.positions(np.vstack((nominal_q,final_q)))
    lookup=collections.Counter();bad=[]
    p_idx=rows.pose[first];m_idx=rows.mass[first]
    for i,pairs in enumerate(hits):
        if not pairs:continue
        phase='nominal' if i<200 else 'final'
        pose=i if i<200 else int(p_idx[i-200]);load=None if i<200 else int(m_idx[i-200])
        bad.append(dict(phase=phase,pose=pose+1,load_index=load,pairs=[[a,b,d*1000] for a,b,d in pairs]))
        lookup.update(('/'.join(sorted((a,b))) for a,b,d in pairs))
    report=dict(id=fid,model=model,split=item['plan']['evaluation_splits'],source_sha256=item['dataset']['sha256'],
        geometry_sha256=asset_hash,algorithm='PhysX cooked convex vertices in their own rigid-link frame; native-validated all-link PoE; broadphase oriented bounds plus independent FCL convex GJK narrowphase in common base frame; exclude identical and directly adjacent rigid bodies',
        all_link_pose_calibration_count=collision.spec['native_poses_checked'],nominal_checks=200,actual_checks=1000,
        nominal_collisions=sum(i['phase']=='nominal' for i in bad),actual_collisions=sum(i['phase']=='final' for i in bad),
        rejected_pose_count=len({i['pose'] for i in bad}),offending_pairs=dict(lookup),status='accepted' if not bad else 'quarantined',
        pair_depth_unit='mm',bad_conditions=bad,checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    destination=ROOT/('collision_check' if not bad else 'collision_rejected')/(fid+'.json')
    store(destination,report)
    print('SCREEN',fid,model,report['status'],report['rejected_pose_count'],flush=True)

def main():
    shard=int(sys.argv[1]);shards=int(sys.argv[2]);cache={};failed=set()
    while not (ROOT/'STOP_COLLISION_SCREEN').exists():
        for f in (ROOT/'receipts').glob('*.json'):
            fid=f.stem
            if int(fid[-8:],16)%shards!=shard or fid in failed or any((ROOT/d/f.name).exists() for d in ['collision_check','collision_rejected']):continue
            item=read(f);model=item['dataset']['robot_model']
            spec=ROOT/'collision_assets'/(model+'.json')
            if not spec.exists():continue
            try:
                if model not in cache:
                    b=spec.read_bytes();cache[model]=ConvexChecks(json.loads(b)),hashlib.sha256(b).hexdigest()
                screen(item,*cache[model])
            except Exception as error:
                failed.add(fid);traceback.print_exc();store(ROOT/'collision_validation'/(fid+'.error.json'),dict(id=fid,error=repr(error),trace=traceback.format_exc()))
        time.sleep(4)
if __name__=='__main__':main()
