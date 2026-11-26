"""Issue a signed-off native canary receipt only for the final generation protocol."""
import json
from audit_dataset import H,one,sha
sid='w7r_ddcff7abd5184f591c6fff86'
spec=next(r for r in map(json.loads,(H/'plan.jsonl').read_text().splitlines()) if r['scene_id']==sid)
check=one(spec)
config=json.loads((H/'scenes'/f'{sid}.json').read_bytes())
receipt=json.loads((H/'receipts'/f'{sid}.json').read_bytes())
record={'independent_dataset_check':check,'native_physics_check':receipt['native'],'collision_coverage':receipt['independent_collision'],
    'world_base_position_mm':config['nominal_base_position_scene_mm'],'world_base_wxyz':config['nominal_base_quaternion_wxyz'],
    'floor_world_z_m':config['scene_frame']['floor_world_z_m'],'generator_sha256':sha(H/'native/generate_world.py'),
    'replaced_preliminary_nonidentity_canary':'archive/off_origin_engineering_pilot'}
path=H/'logs/world_datum_pilot.json'
tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(path)
print(check)

