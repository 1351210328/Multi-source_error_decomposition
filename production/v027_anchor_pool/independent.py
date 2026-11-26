"""Full common-base PoE collision audit independent of the generator's native-link-state pathway."""
import csv
import numpy as np
def validate(robot,csv_path,nominal,actual,data,plan):
    with csv_path.open() as handle:
        selected=[r for r in csv.DictReader(handle) if r['repeat_id']=='1']
    min_link=1e9;min_tcp=1e9
    for name,mark,base,part in [('ideal','ideal',nominal,[r for r in selected if float(r['payload_mass_kg'])==0]),('actual','actual_raw',actual,selected)]:
        if len(part)!=(200 if name=='ideal' else 1000):raise ValueError('Wrong number of checked states')
        q=np.deg2rad([[float(row[f'joint_angle_{name}_{a}_deg']) for a in range(1,7)] for row in part])
        transforms=robot.shape_checker.transforms(q)
        hits=robot.shape_checker.intersection(transforms)
        if any(hits):
            i=next(i for i,h in enumerate(hits) if h)
            raise ValueError(f'Independent native-cooked geometry collision {name} {i} {hits[i]}')
        min_link=min(min_link,float((transforms[:,:,:3,3]@base[2,:3]+base[2,3]).min()))
        min_tcp=min(min_tcp,min(float(r[f'tcp_position_{mark}_z_mm']) for r in part)/1000)
    if min_link<.015-1e-6 or min_tcp<.03-1e-6:raise ValueError('Independent floor violation')
    return dict(id=data['scene_id'],parent=plan['parent_fixed_scene_id'],source_sha256=data['sha256'],geometry_sha256=robot.collision_geometry_sha256,
        status='accepted',nominal_checks=200,actual_checks=1000,nominal_collisions=0,actual_collisions=0,minimum_link_origin_height_m=min_link,minimum_tcp_height_m=min_tcp,
        method='native PhysX per-link transforms at generation, independent native-calibrated all-link PoE for full exported-table audit; FCL convex or exact authored primitive narrowphase in both cases')
