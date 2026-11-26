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
    def evaluate(q):
        t,_=robot.read(q,nominal)
        def unsafe(t):
            return t[2,3]<.03 or np.min(robot.view.get_link_transforms()[0,:,2])<.015 or bool(robot.collision_pairs())
        if unsafe(t):return None
        loc=[];chol=[];current=[]
        try:
            for j,m in enumerate(masses):
                st=equilibrium(robot,q,bias,comp,m,actual)
                if unsafe(st[0]):return None
                if np.min(np.minimum(q-robot.limits[:,0],robot.limits[:,1]-q))<np.deg2rad(5):
                    for flags in (0,1,2):equilibrium(robot,q,bias if flags&2 else np.zeros(6),comp,m,actual if flags&1 else nominal)
                mu,_,L=field_at(field,t,m/robot.rating)
                loc.append((st[0][:3,3]-t[:3,3])*1000+mu);chol.append(L)
                current.append(st)
        except RuntimeError as error:
            if 'hard joint limits' in str(error):return None
            raise
        return q,t,current,np.array(loc),np.array(chol)
    def cost(i,v):
        q,t,states_,locations,chols=v
        return sum(np.linalg.norm(locations[j]+draws[i][j]@chols[j].T,axis=1).sum() for j in range(len(masses)))
    def keep(i,v):
        qs[i],ideal[i],states[i]=v[:3];norm_sums[i]=cost(i,v)
    for i,q in enumerate(originals):
        if i not in bad:
            value=evaluate(q)
            if value is None:bad.add(i)
            else:keep(i,value)
    bad_sorted=sorted(bad);rows_count=int(sum(repeats)*len(masses));unchanged_sum=norm_sums.sum()
    low=max(.99*target,.8*model_target)*rows_count-unchanged_sum;high=min(1.01*target,1.2*model_target)*rows_count-unchanged_sum
    if not bad_sorted:raise ValueError('No unsafe poses available for anchored recovery')
    counts=40;pool=[];trials=0
    for i in bad_sorted:
        candidates=[]
        for attempt in range(3000*counts):
            trials+=1
            q=rng.uniform(lo,hi,size=6).astype(np.float32).astype(float);v=evaluate(q)
            if v is not None:candidates.append(v)
            if len(candidates)==counts:break
        if len(candidates)!=counts:raise ValueError('Insufficient geometry-only options for one anchor pose')
        pool.append(candidates)
    costs=np.array([[cost(i,v) for v in cand] for i,cand in zip(bad_sorted,pool)])
    if costs.min(axis=1).sum()>high or costs.max(axis=1).sum()<low:raise ValueError('Frozen mean outside finite pool support without changing any shared parameters')
    def probabilities(scale):
        logits=costs*scale;logits-=logits.max(axis=1,keepdims=True);p=np.exp(logits);return p/p.sum(axis=1,keepdims=True)
    natural=float(costs.mean(axis=1).sum())
    def tilt_for(goal):
        left,right=-1024.,1024.
        for _ in range(64):
            mid=(left+right)/2
            if (probabilities(mid)*costs).sum()<goal:left=mid
            else:right=mid
        return (left+right)/2
    if low<=natural<=high:tilt=0.;goal=natural
    else:
        boundary=low if natural<low else high
        edge_tilt=tilt_for(boundary)
        cushion=min(.2*(high-low),1/max(abs(edge_tilt),1e-12))
        goal=boundary+cushion if natural<low else boundary-cushion
        tilt=tilt_for(goal)
    pr=probabilities(tilt);cdf=pr.cumsum(axis=1);cdf[:,-1]=1.;ix=np.arange(len(bad_sorted));history=[]
    for proposal in range(250000):
        chosen=(rng.random((len(bad_sorted),1))>cdf).sum(axis=1)
        total=float(costs[ix,chosen].sum())
        if not low<=total<=high:continue
        # Restore uniform weight across all assignments in the allowed WHOLE-SCENE interval.
        # p_tilt(a) is proportional to exp(tilt * sum_i cost_i(a_i)).
        log_accept=-tilt*(total-(low if tilt>=0 else high))
        if np.log(max(float(rng.random()),1e-300))>min(log_accept,0.):continue
        for i,candidates,j in zip(bad_sorted,pool,chosen):keep(i,candidates[j])
        history=[(total+unchanged_sum)/rows_count]
        break
    else:raise ValueError('No accepted whole-scene assignment among 250000 boundary-tilted proposals')
    rejected=[dict(pose_id=f'p{i+1:03d}',old_command_deg=np.rad2deg(originals[i]).tolist(),new_command_deg=np.rad2deg(qs[i]).tolist()) for i in sorted(bad)]
    screening=dict(method='Keep admissible archived parent poses, uniformly draw replacements across native joint limits with original margins, reject invalid nominal/loaded geometries and floor',
         candidate_count=trials,final_state_pose_replacements=rejected,unchanged_pose_count=200-len(bad),complete_replacement_set_proposal_count=proposal+1,independent_uniform_geometry_options_per_pose=counts,finite_set_importance_tilt=tilt,finite_pool_unconditioned_total_mm=natural,proposal_expected_total_mm=goal,admissible_replacement_sum_interval_mm=[low,high],whole_scene_rejection_rule="uniform on eligible assignments within fixed geometry-only candidate pools; exponential proposal exactly corrected by whole-scene rejection weight")
    previous=cfg['total_error_calibration']
    calibration=dict(parent_calibration=previous,model_target_mean_norm_mm=model_target,scene_target_mean_norm_mm=target,scene_target_interval_mm=[.8*model_target,1.2*model_target],
        method='All archived installation/bias/compliance and Gaussian-field parameters held exactly. Randomly select entire replacement sets from finite, independently uniform geometry-only pools; corrected importance sampling gives uniform mass to each eligible full assignment within the pool.',
        repeat_noise_scaled=False,exported_positions_scaled=False,parameter_gain=1.,final_states_screened=1000,final_state_overlap_conditions=0,
        replacement_set_means_mm=history,relative_tolerance=.01)
    return dict(metadata=metadata,qs=qs,ideal=np.array(ideal),screening=screening,repeats=repeats,target=target,actual=actual,translation=translation,euler=euler,
        bias=bias,compliance=comp,field=field,masses=masses,states=states,calibration=calibration,reference=cfg['compliance_reference'],checks=native_check(robot,qs,actual))
