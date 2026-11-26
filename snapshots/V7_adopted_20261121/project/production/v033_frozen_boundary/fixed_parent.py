"""Replace only unsafe legacy poses; never recalibrate or change the frozen parent parameter field."""
import copy,csv,hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation as R
def prepare(robot,plan,nominal,equilibrium,field_at,native_check,model_target,root):
    parent=plan['parent_fixed_scene_id']
    snapshot=json.loads((root/'plans/legacy_frozen_parent_snapshot.json').read_text())[parent]
    cfg_file=root.parent/'scenes'/(parent+'.json');csv_file=root.parent/'data'/(parent+'.csv')
    assert hashlib.sha256(cfg_file.read_bytes()).hexdigest()==snapshot['scene_sha256'] and hashlib.sha256(csv_file.read_bytes()).hexdigest()==snapshot['csv_sha256']
    cfg=json.loads(cfg_file.read_text())
    with csv_file.open() as fp:rows=[r for r in csv.DictReader(fp) if r['repeat_id']=='1']
    originals=np.deg2rad([[float(row[f'joint_angle_ideal_{a}_deg']) for a in range(1,7)] for row in rows if float(row['payload_mass_kg'])==0])
    final_original=np.deg2rad([[float(row[f'joint_angle_actual_{a}_deg']) for a in range(1,7)] for row in rows])
    assert originals.shape==(200,6) and final_original.shape==(1000,6)
    engine=robot.shape_checker
    collisions=engine.positions(np.vstack([originals,final_original]));bad={i if i<200 else (i-200)//5 for i,hits in enumerate(collisions) if hits}
    true_nominal=np.array(cfg['nominal_base_position_scene_mm'])/1000
    if not np.allclose(true_nominal,nominal[:3,3],atol=1e-10,rtol=0):raise ValueError('Frozen parent installation differs')
    translation=np.array(cfg['installation_translation_scene_mm']);euler=np.array(cfg['installation_euler_scene_deg'])
    bias=np.deg2rad(cfg['joint_offset_deg']);comp=np.array(cfg['joint_compliance_rad_per_nm']);field=cfg['unknown_field']
    actual=nominal.copy();actual[:3,3]+=translation/1000;actual[:3,:3]=R.from_euler('xyz',euler,degrees=True).as_matrix()@nominal[:3,:3]
    repeats=np.array(cfg['repeat_counts_per_pose'],int);masses=cfg['payload_mass_levels_kg'];target=cfg['total_error_calibration']['scene_target_mean_norm_mm']
    metadata=robot.metadata();qs=originals.copy();states=[None]*200;ideal=[None]*200;norm_sums=np.zeros(200)
    noise_rng=np.random.default_rng(plan['noise_seed'])
    draws=[[noise_rng.normal(size=(int(rep),3)) for _ in masses] for rep in repeats]
    lo=robot.limits[:,0]+np.deg2rad(.1);hi=robot.limits[:,1]-np.deg2rad(.1)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256((parent+'|repair_pose_v1').encode()).digest()[:8],'big'))
    def accept(i,q):
        t,_=robot.read(q,nominal)
        def unsafe(t, angle):
            exported_q=np.deg2rad([float(format(a,'.12g')) for a in np.rad2deg(angle)])
            if any(engine.positions(np.stack((angle,exported_q)))):return True
            return t[2,3]<.03 or np.min(robot.view.get_link_transforms()[0,:,2])<.015 or bool(robot.collision_pairs())
        if unsafe(t,q):return False
        normalized=[];current=[]
        try:
            for j,m in enumerate(masses):
                st=equilibrium(robot,q,bias,comp,m,actual)
                if unsafe(st[0],st[1]):return False
                if np.min(np.minimum(q-robot.limits[:,0],robot.limits[:,1]-q))<np.deg2rad(5):
                    for flags in (0,1,2):equilibrium(robot,q,bias if flags&2 else np.zeros(6),comp,m,actual if flags&1 else nominal)
                mu,_,L=field_at(field,t,m/robot.rating)
                normalized.extend(np.linalg.norm((st[0][:3,3]-t[:3,3])*1000+mu+draws[i][j]@L.T,axis=1))
                current.append(st)
        except RuntimeError as error:
            if 'hard joint limits' in str(error):return False
            raise
        ideal[i]=t;states[i]=current;qs[i]=q;norm_sums[i]=sum(normalized)
        return True
    for i,q in enumerate(originals):
        if i not in bad and not accept(i,q):bad.add(i)
    trials=0;history=[]
    for attempt in range(16):
        for i in sorted(bad):
            for _ in range(1000):
                trials+=1
                if accept(i,rng.uniform(lo,hi).astype(np.float32).astype(float)):break
            else:raise RuntimeError(f'Anchor {parent}: no geometrically admissible uniform replacement after 1000 attempts')
        measured=float(norm_sums.sum()/(sum(repeats)*len(masses)));history.append(measured)
        if abs(measured-target)<=.01*target and .8*model_target<=measured<=1.2*model_target:break
    else:raise RuntimeError(f'Frozen parent could not meet 1% realized mean under 16 complete geometry-only replacement-set proposals: target={target}, range={min(history)},{max(history)}')
    rejected=[dict(pose_id=f'p{i+1:03d}',old_command_deg=np.rad2deg(originals[i]).tolist(),new_command_deg=np.rad2deg(qs[i]).tolist()) for i in sorted(bad)]
    screening=dict(method='Keep admissible archived parent poses, uniformly draw replacements across native joint limits with original margins, reject invalid nominal/loaded geometries and floor',
         candidate_count=trials,final_state_pose_replacements=rejected,unchanged_pose_count=200-len(bad),complete_replacement_set_proposal_count=len(history))
    previous=cfg['total_error_calibration']
    calibration=dict(parent_calibration=previous,model_target_mean_norm_mm=model_target,scene_target_mean_norm_mm=target,scene_target_interval_mm=[.8*model_target,1.2*model_target],
        method='All archived installation/bias/compliance and Gaussian-field parameters held exactly. Accept the entire geometry-only replacement set if it satisfies the original file-level mean criterion.',
        repeat_noise_scaled=False,exported_positions_scaled=False,parameter_gain=1.,final_states_screened=1000,final_state_overlap_conditions=0,
        replacement_set_means_mm=history,relative_tolerance=.01)
    return dict(metadata=metadata,qs=qs,ideal=np.array(ideal),screening=screening,repeats=repeats,target=target,actual=actual,translation=translation,euler=euler,
        bias=bias,compliance=comp,field=field,masses=masses,states=states,calibration=calibration,reference=cfg['compliance_reference'],checks=native_check(robot,qs,actual))
