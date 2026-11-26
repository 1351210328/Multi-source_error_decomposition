"""Aggregate acceptance checks from every formal installation's native replay."""
import hashlib,json
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent
def main():
    audit=json.loads((H/'audit.json').read_bytes())
    receipts=[json.loads(p.read_bytes()) for p in (H/'receipts').glob('*.json')]
    assert len(receipts)==audit['physical_scenes']==4300
    native=[r['native'] for r in receipts];collision=[r['independent_collision'] for r in receipts]
    conditions=sum(r['independent_counterfactual_conditions'] for r in native)
    numerical={k:max(float(x[k]) for x in native) for k in (
        'maximum_position_difference_mm','maximum_rotation_difference_deg','maximum_source_position_difference_mm','maximum_source_rotation_difference_deg')}
    floor={k:min(float(x[k]) for x in collision) for k in ('minimum_link_origin_clearance_m','minimum_tcp_clearance_m')}
    result={'accepted_total':len(receipts),'source_audit_sha256':hashlib.sha256((H/'audit.json').read_bytes()).hexdigest(),
        'full_native_terminal_state_replays':sum(r['native_replay'] for r in native),'independent_counterfactual_conditions':conditions,
        'independent_counterfactual_switch_states':conditions*8,'maximum_roundtrip_discrepancies':numerical,
        'independent_collision_nominal_poses':sum(r['nominal_checks'] for r in collision),'independent_collision_actual_conditions':sum(r['actual_checks'] for r in collision),
        'collisions_in_exported_conditions':sum(r['nominal_collisions']+r['actual_collisions'] for r in collision),'minimum_exported_floor_clearance_m':floor,
        'current_errors':len(list((H/'errors').glob('*.json'))),'recovered_incidents':len(list((H/'logs').glob('*.recovered.*.json')))}
    tmp=H/'native_validation_summary.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(H/'native_validation_summary.json')
    return result
if __name__=='__main__':print(json.dumps(main()))

