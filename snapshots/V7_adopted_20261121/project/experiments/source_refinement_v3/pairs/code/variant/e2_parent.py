"""Hold the parent's 200 commands, load levels, installation, C0, zero offsets, Gaussian field and noise identities fixed."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
def prepare(robot,plan,nominal,equilibrium,field_at,native_check,model_target,root):
    strict=Path(plan['parent_data_root']);parent=plan['paired_parent_id']
    cfgpath=strict/'scenes'/(parent+'.json');table=strict/'data'/(parent+'.csv')
    if hashlib.sha256(cfgpath.read_bytes()).hexdigest()!=plan['paired_parent_scene_sha256'] or hashlib.sha256(table.read_bytes()).hexdigest()!=plan['paired_parent_sha256']:raise ValueError('Parent no longer matches preregistration')
    cfg=json.loads(cfgpath.read_text())
    with table.open() as fp:qs=np.deg2rad([[float(row[f'joint_angle_ideal_{j}_deg']) for j in range(1,7)] for row in csv.DictReader(fp) if row['repeat_id']=='1' and float(row['payload_mass_kg'])==0])
    if qs.shape!=(200,6):raise ValueError('Parent grid incomplete')
    translation=np.array(cfg['installation_translation_scene_mm']);euler=np.array(cfg['installation_euler_scene_deg']);bias=np.deg2rad(cfg['joint_offset_deg'])
    comp=np.array(cfg['joint_compliance_rad_per_nm']);field=cfg['unknown_field'];masses=cfg['payload_mass_levels_kg'];repeats=np.array(cfg['repeat_counts_per_pose'])
    translation+=np.asarray(plan['delta_translation_mm'])
    euler+=np.asarray(plan['delta_euler_deg'])
    bias+=np.deg2rad(plan['delta_joint_deg'])
    field=dict(field,mean_amplitude_mm=(np.asarray(field['mean_amplitude_mm'])*plan['field_gain']).tolist())
    actual=nominal.copy();actual[:3,3]+=translation/1000;actual[:3,:3]=R.from_euler('xyz',euler,degrees=True).as_matrix()@nominal[:3,:3]
    out=[];targets=[]
    for pose,q in enumerate(qs):
        t,_=robot.read(q,nominal)
        if robot.collision_pairs() or t[2,3]<.03 or np.min(robot.view.get_link_transforms()[0,:,2])<.015:raise ValueError(f'E2 unsafe nominal condition at p{pose+1:03d}')
        targets.append(t);current=[]
        for mi,m in enumerate(masses):
            st=equilibrium(robot,q,bias,comp,m,actual)
            if robot.collision_pairs() or st[0][2,3]<.03 or np.min(robot.view.get_link_transforms()[0,:,2])<.015:raise ValueError(f'E2 unsafe actual condition p{pose+1:03d}/m{mi}')
            current.append(st)
        out.append(current)
    source=cfg['total_error_calibration']
    cal=dict(method='paired holdout intervention, no rescaling; parent design target retained only as reference',
        parent_reference_target_mm=source['scene_target_mean_norm_mm'],parent_observed_mean_mm=source['observed_mean_error_norm_mm'],
        final_states_screened=1000,parameter_gain=1.,repeat_noise_scaled=False,exported_positions_scaled=False)
    return dict(metadata=robot.metadata(),qs=qs,ideal=np.array(targets),screening=dict(method='all original commands and repeats preserved; all native conditions re-screened with intervention geometry',unchanged_pose_count=200),
        repeats=repeats,target=source['scene_target_mean_norm_mm'],actual=actual,translation=translation,euler=euler,bias=bias,compliance=comp,field=field,masses=masses,
        states=out,calibration=cal,reference={'parent':cfg['compliance_reference'],'e2_alpha':robot.e2_alpha,'tau_reference_nm':robot.e2_tau_reference_nm},checks=native_check(robot,qs,actual))
