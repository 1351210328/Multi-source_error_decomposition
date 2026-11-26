"""Batch exact-candidate narrowphase in the base frame, then independently confirm each accepted native pose."""
import copy
import numpy as np
from world_datum import FLOOR_WORLD_Z_M,MINIMUM_TCP_WORLD_Z_M,MINIMUM_LINK_WORLD_Z_M

def bounded(robot,rng,count,base,lo,hi):
    engine=robot.shape_checker
    output=[];native=[];trials=0;floor_count=0;hit_count=0;batch=1024 if count>=50 else 64
    last=robot.last_idx;flange=robot.last_to_tcp[:3,3]
    minimum=np.full(3,np.inf);maximum=np.full(3,-np.inf)
    while len(output)<count:
        start=copy.deepcopy(rng.bit_generator.state)
        qs=rng.uniform(lo,hi,size=(batch,6)).astype(np.float32).astype(float)
        frames=engine.transforms(qs)
        tcp=(frames[:,last,:3,:3]@flange)+frames[:,last,:3,3]
        floor=((tcp@base[2,:3]+base[2,3])<MINIMUM_TCP_WORLD_Z_M)|((frames[:,:,:3,3]@base[2,:3]+base[2,3]).min(axis=1)<MINIMUM_LINK_WORLD_Z_M)
        hits=[None]*batch
        valid=np.flatnonzero(~floor)
        for i,r in zip(valid,engine.intersection(frames[valid])):hits[i]=r
        used=batch
        for i,q in enumerate(qs):
            trials+=1;minimum=np.minimum(minimum,tcp[i]);maximum=np.maximum(maximum,tcp[i])
            if trials>max(count*1500,6000) or (trials>=6000 and not output):raise RuntimeError(f'Insufficient admissible configurations for {robot.key}: {len(output)}/{trials}, floor={floor_count}, convex={hit_count}')
            if floor[i]:floor_count+=1;continue
            if hits[i]:hit_count+=1;continue
            pose,_=robot.read(q,base)
            if pose[2,3]<MINIMUM_TCP_WORLD_Z_M or np.min(robot.view.get_link_transforms()[0,:,2])<MINIMUM_LINK_WORLD_Z_M:floor_count+=1;continue
            if robot.collision_pairs():hit_count+=1;continue
            output.append(q);native.append(pose)
            if len(output)==count:used=i+1;break
        if used<batch:
            rng.bit_generator.state=start
            rng.uniform(lo,hi,size=(used,6))
    return np.array(output),np.array(native),dict(method='independent uniform in registered local joint neighbourhood; native-verified PoE/cooked-hull FCL collision rejection, then native per-link confirmation',
        candidate_count=trials,rejected_floor=floor_count,rejected_self_collision=hit_count,joint_ranges_deg=np.rad2deg(np.column_stack([lo,hi])).tolist(),
        joint_limit_margin_deg=.1,nominal_base_candidate_tcp_bounds_mm=[(minimum*1000).tolist(),(maximum*1000).tolist()],
        candidate_max_radius_mm=float(np.linalg.norm(tcp,axis=1).max()*1000),floor_scene_z_mm=FLOOR_WORLD_Z_M*1000,minimum_tcp_scene_z_mm=MINIMUM_TCP_WORLD_Z_M*1000,minimum_body_origin_scene_z_mm=MINIMUM_LINK_WORLD_Z_M*1000,
        collision_method='exact authored primitive or PhysX-cooked convex in native rigid-body frames; direct and certified frozen-tool mating pairs excluded')

def sample(robot,rng,count,base):
    # A new installation begins with its full nominal sample bank; later single
    # replacements must always use the same registered pose neighbourhood.
    if count>1:
        software_lo=robot.limits[:,0]+np.deg2rad(.1)
        software_hi=robot.limits[:,1]-np.deg2rad(.1)
        halfwidth=np.deg2rad(np.r_[rng.uniform(12.,28.,3),rng.uniform(10.,22.,3)])
        halfwidth=np.minimum(halfwidth,.225*(software_hi-software_lo))
        anchors,_,_=bounded(robot,rng,1,base,software_lo+halfwidth,software_hi-halfwidth)
        anchor=anchors[0]
        robot.local_reference=(anchor,halfwidth)
    anchor,halfwidth=robot.local_reference
    poses,T,report=bounded(robot,rng,count,base,anchor-halfwidth,anchor+halfwidth)
    report.update(anchor_deg=np.rad2deg(anchor).tolist(),halfwidth_deg=np.rad2deg(halfwidth).tolist())
    return poses,T,report
