"""Enumerate the fixed-tool four-bar mating pairs and verify relative transforms under arm motion."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'v016_geometry'));from hulls import ConvexChecks
for path in (root/'collision_assets').glob('*.json'):
    key=path.stem
    if not (key.startswith('kawasaki_') or key.startswith('denso_')):continue
    source=json.loads(path.read_text());solver=ConvexChecks(source);model=json.loads((root/'models'/path.name).read_text())
    if not any('knuckle' in n for n in model['native_physics_link_names']):continue
    limits=np.deg2rad(model['joint_limits_deg']);rng=np.random.default_rng(731)
    poses=solver.transforms(rng.uniform(limits[:,0],limits[:,1],size=(80,6)))
    allowed=[]
    for side in ['left','right']:
        a=f'{side}_inner_finger';b=f'{side}_inner_knuckle'
        i=source['link_names'].index(a);j=source['link_names'].index(b)
        if source['joint_enabled_by_link'][i]!=source['joint_enabled_by_link'][j]:raise ValueError('Mating parts are not fixed relative to each other')
        relatives=np.linalg.inv(poses[:,i])@poses[:,j];maximum=float(np.max(np.abs(relatives-relatives[:1])))
        if maximum>1e-9:raise ValueError('Relative transform is not fixed')
        allowed.append(dict(bodies=[a,b],reason='Same-side knuckle and inner finger of the frozen RG linkage; fixed tool assembly mating pair only',
                            relative_matrix_m=relatives[0].tolist(),relative_matrix_maximum_delta=maximum,checked_configurations=80))
    result=dict(model=key,allowed=allowed,scope='Only these two intra-tool mating pairs. Arm-tool, opposing fingers and other non-neighbor pairs remain active.',
                native_kinematics_validation_poses=source['native_poses_checked'],source_geometry_query=path.name)
    (root/'tool_pair_evidence'/path.name).write_text(json.dumps(result,indent=2))
