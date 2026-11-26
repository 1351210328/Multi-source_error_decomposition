"""Issue the V8 generation completion receipt only after all partitions and native audits."""
from pathlib import Path
from hashlib import sha256
import json, time, subprocess, sys
H=Path(__file__).resolve().parent;P=H.parent/'protocol'
def digest(p):
    h=sha256()
    with p.open('rb') as f:
        while b:=f.read(4*1024*1024):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n');tmp.replace(p)
def main():
    if len(sys.argv)>1 and sys.argv[1]=='register':
        deps=read(P/'generation_assets.json')
        scripts=sorted(p for p in (H/'native').glob('*') if p.is_file())
        scripts+=[H/n for n in ('create_plan.py','adaptive_dispatch.py','launch.sh','audit_roles.py','audit_dataset.py','native_validation_summary.py','asset_lock.py','verify_freshness.py','finish.py','run.sh','watch.sh','physical_retry.py')]
        write(P/'generation_software.json',dict(source_sha256={str(p.relative_to(H)):digest(p) for p in scripts},nominal_assets_sha256=digest(P/'generation_assets.json'),plan_sha256=digest(H/'plan.jsonl'),python_runtime='Isaac Sim embedded Python for PhysX; genshin for schedules and audits.',simulator=deps['isaac_version'],native_scope='43 registered six-revolute assets, 200 full-range collision-screened commanded poses with 5 mass levels and 1-3 arrivals per pose; default world coordinate, no free base rotation; robot-first-axis gauge convention unchanged.',source_transition='The initial startup missed pose_sampler.py and produced no observations. It was corrected before successful startup. Initial workers read the installed nominal CAD/collider assets; later workers read the V8 snapshot whose complete asset fingerprints match them. No fitted observations are shared.'))
        return
    while not (H/'native_validation_summary.json').exists():time.sleep(12)
    lock=read(P/'generation_software.json')
    assert all(digest(H/k)==v for k,v in lock['source_sha256'].items())
    assets=read(P/'generation_assets.json');assert digest(P/'generation_assets.json')==lock['nominal_assets_sha256']
    for k,v in assets['resolved_file_sha256'].items():assert digest(H/'nominal_assets'/'isaac_assets'/k)==v,k
    for k,v in assets['supporting_collision_assets_sha256'].items():assert digest(H/'nominal_assets'/k)==v,k
    subprocess.run([sys.executable,str(H/'verify_freshness.py'),'finish'],check=True)
    audit=read(H/'audit.json');native=read(H/'native_validation_summary.json')
    assert audit['physical_scenes']==native['accepted_total']==4300 and audit['verified_csv_records']==audit['rows']
    assert native['full_native_terminal_state_replays']==4300000 and native['independent_counterfactual_switch_states']==344000
    assert native['collisions_in_exported_conditions']==0 and native['current_errors']==0
    files=[H/'audit.json',H/'native_validation_summary.json',H/'accepted.jsonl',H/'plan.jsonl',H/'effective_plan.jsonl',P/'generation_assets.json',P/'generation_software.json',P/'generation_independence_final.json',P/'generation_independence.json']
    files+=sorted(H.glob('*_VERIFIED.json'))+sorted(H.glob('accepted_*.jsonl'))
    out=dict(version='V8',models=43,installations=4300,physical_records=audit['rows'],training_records=audit['roles']['train']['rows'],roles=audit['roles'],all_4300_newly_sampled=True,summary_native=native,position_closure_mm=audit['max_world_closure_mm'],orientation_closure_deg=audit['max_angle_closure_deg'],files={str(p.relative_to(H.parent)):digest(p) for p in files})
    write(H/'COMPLETE.json',out);write(P/'generation_COMPLETE.json',out)
    print('V8 COMPLETE',audit['rows'],digest(H/'COMPLETE.json'),flush=True)
if __name__=='__main__':main()
