"""Check designed no-load invariance and changed physical responses on complete development parents only."""
import json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1];e2=p/'e2_v1';strict=p/'strict_v1'
results=[]
for line in (e2/'development_paired.jsonl').read_text().splitlines():
    family=json.loads(line);parent=family['paired_parent_id']
    with np.load(strict/'base_views_v2'/(parent+'.npz')) as source:
        ref=source['total_position_mean_mm'];turn=source['total_orientation_rotvec_deg']
    for r in family['interventions']:
        with np.load(e2/'base_views_v2'/(r['id']+'.npz')) as source:
            pos=source['total_position_mean_mm'];rot=source['total_orientation_rotvec_deg']
        delta=pos-ref
        if np.linalg.norm(delta[:,0],axis=1).max()>.002 or np.linalg.norm(rot[:,0]-turn[:,0],axis=1).max()>.0002:raise ValueError('No-load response changed under the intervention')
        rms=float(np.sqrt(np.mean(np.sum(delta[:,1:]**2,axis=-1))))
        if rms<=1e-5:raise ValueError('Intervention gave no measurable simulated mean change')
        results.append(dict(parent=parent,model=r['model'],kind=r['mechanism'],max_zero_mass_position_difference_mm=float(np.linalg.norm(delta[:,0],axis=1).max()),
          max_zero_mass_orientation_difference_deg=float(np.linalg.norm(rot[:,0]-turn[:,0],axis=1).max()),loaded_physical_response_change_vector_rms_mm=rms))
(e2/'development_intervention_physics.json').write_text(json.dumps(dict(scope='generator-only consistency, no trained predictions; development parents only',results=results),indent=2));print('checked',len(results))
