"""Fresh fixed-world synthetic load-identification benchmark, after development lock."""
from geometry_panel import Arm, block, pose, np, Rotation, permutations
def installation(arm,rng):
    n_pose=160;mass_order=np.array([0.,.21,.48])*arm.rating
    commands=np.deg2rad(rng.uniform([-95,-60,-65,-120,-70,-120],[95,55,70,120,70,120],(n_pose,6)))
    q=np.repeat(commands,3,axis=0)
    tags=np.tile(np.arange(3),n_pose)
    mass=mass_order[tags]
    flange,tcp,_,_=arm.fk(q)
    com=np.array([0.,0.,95.])
    t=rng.normal(0,.95,3);rotation=Rotation.from_rotvec(np.r_[rng.normal(0,.055,2),0.],degrees=True).as_matrix()
    offset=np.deg2rad(rng.normal(0,.043,6));compliance=np.exp(rng.uniform(np.log(3e-8),np.log(9e-7),6))
    fields={}
    for state in range(8):
        rot=rotation if state&1 else np.eye(3)
        shift=t if state&1 else 0.
        ref=q+(offset if state&2 else 0.)
        current=ref.copy()
        if state&4:
            g=rot.T@np.array([0.,0.,-9.81])
            for it in range(10):
                f,_,ax,oc=arm.fk(current)
                point=f[:,:3,3]+f[:,:3,:3]@com
                lever=(point[:,None,:]-oc)/1000
                torque=np.sum(np.cross(lever,mass[:,None,None]*g)*ax,axis=-1)
                updated=ref+torque*compliance
                diff=np.max(np.abs(updated-current));current=updated
                if diff<1e-12:break
            if diff>1e-10:raise ValueError('static equilibrium failed')
        _,actual,_,_=arm.fk(current)
        pos=actual[:,:3,3]@rot.T+shift-tcp[:,:3,3]
        angular=Rotation.from_matrix(rot@actual[:,:3,:3]@tcp[:,:3,:3].transpose(0,2,1)).as_rotvec(degrees=True)
        fields[state]=np.column_stack([pos,angular])
    truth=np.zeros((len(q),4,6))
    for order in permutations(range(3)):
        state=0
        for j in order:
            nxt=state|(1<<j);truth[:,j]+=(fields[nxt]-fields[state])/6;state=nxt
    u=np.column_stack((np.ones(len(q)),np.sin(q[:,0]+q[:,2]),np.cos(q[:,1]-q[:,4]),mass/arm.rating))
    truth[:,3,:3]=u@rng.normal(0,.3,(4,3))
    truth[:,3,3:]=u@rng.normal(0,.008,(4,3))
    total=fields[7]+truth[:,3]
    if np.max(np.abs(total-truth.sum(1)))>1e-8:raise ValueError('Shapley label closure')
    y=total[:,:3]+rng.normal(0,.01,(len(q),3))
    coordinate_system=dict(output_frame='scene',nominal_base_position_mm=[0,0,0],nominal_base_orientation_wxyz=[1,0,0,0],
        units=dict(position='mm',angle='deg',compliance='rad/(N*m)',structure_matrix_translation='m'),
        scene_frame=dict(datum='fixed test-cell world',up_axis='Z',gravity_m_s2=[0,0,-9.81]))
    scene=dict(robot_nominal=arm.geometric_inputs(),coordinate_system=coordinate_system,fixed_auxiliary_joint_positions_rad={})
    scene.update({f:block() for f in ('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm')})
    loads={str(i):dict(mass_kg=block(float(m)),com_flange_mm=block(com.tolist())) for i,m in enumerate(mass_order)}
    fpose,tpose=pose(flange),pose(tcp)
    def row(i,support):
        r=dict(command_joint_deg=np.rad2deg(q[i]).tolist(),target_pose=tpose[i],nominal_flange_pose=fpose[i],load_group=str(tags[i]))
        if support:
            r['total_position_error_mm']=y[i].tolist()
            for k in ('actual_orientation_wxyz','joint_feedback_deg','measurement_precision_mm','measurement_method','data_quality','repeat_index','batch_token'):r[k]=block()
        return r
    order=rng.permutation(n_pose);support_poses=order[:96];query_ids=(3*order[96:,None]+np.arange(3)).ravel()
    load_first=rng.integers(0,3,len(support_poses))
    pool=np.concatenate([3*support_poses+(load_first+k)%3 for k in range(3)])
    assert len(set(pool)&set(query_ids))==0
    inputs=dict(scene=scene,load_groups=loads,query=[row(i,False) for i in query_ids])
    scene.update(installation_translation_mm=block(t.tolist()),installation_rotation_wxyz=block(Rotation.from_matrix(rotation).as_quat(scalar_first=True).tolist()),joint_offset_deg=block(np.rad2deg(offset).tolist()),joint_compliance_rad_per_nm=block(compliance.tolist()))
    for group in loads.values():group['mass_kg']=block()
    angular_noise=rng.normal(0,.001,(len(total),3))
    observed=(Rotation.from_rotvec(total[:,3:]+angular_noise,degrees=True)*Rotation.from_matrix(tcp[:,:3,:3])).as_quat(scalar_first=True)
    supports=[dict(row(i,True),actual_orientation_wxyz=block(observed[i].tolist())) for i in pool]
    return inputs,supports,truth[query_ids],total[query_ids]


