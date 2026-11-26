"""Verify V8 identities against frozen historical receipt hashes without opening historical arrays."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;P=H.parent/'protocol'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def dump(p,v):
    t=p.with_suffix('.new');t.write_text(json.dumps(v,sort_keys=True,indent=2)+'\n');t.replace(p)
def main():
    arg=argparse.ArgumentParser();arg.add_argument('mode',choices=('declare','finish'));args=arg.parse_args()
    seed_keys=['scene_seed','repeat_seed','noise_seed','target_seed']
    plan=lines(H/'plan.jsonl')
    assert len({r['scene_id'] for r in plan})==4300 and len({r['physical_instance_id'] for r in plan})==4300
    for k in seed_keys:assert len({r[k] for r in plan})==4300
    if args.mode=='declare':
        past=H.parents[1]/'rebuild_v7_20261121/generation'
        cases=lines(past/'plan.jsonl');array_digests=set();data_digests=set()
        for r in cases:
            d=read(past/'receipts'/(r['scene_id']+'.json'))['sha256'];sid=r['scene_id']
            array_digests.add(d['arrays/'+sid+'.npz']);data_digests.add(d['data/'+sid+'.csv'])
        assert len(array_digests)==len(data_digests)==4300
        for k in ['scene_id','physical_instance_id',*seed_keys]:
            assert {r[k] for r in cases}.isdisjoint(r[k] for r in plan),k
        for rr in plan:
            assert rr['role'] in ('train','development','calibration','test','heldout_model')
        dump(P/'generation_parent_fingerprints.json',dict(prior_plan_sha256=sha(past/'plan.jsonl'),array_sha256=sorted(array_digests),csv_sha256=sorted(data_digests),scene_seeds=sorted(r['scene_seed'] for r in cases)))
        report={'new_seed_namespace':'world-V8-native-independent-20261121-r1','parent_asset_access':'Only original plan and receipt hashes for the independence audit; no historical observed arrays supplied to the generator. Nominal CAD and collider files intentionally shared in content.','previous_cases':len(cases),'v8_cases':len(plan),'overlapping_ids_and_seeds':{k:0 for k in ['scene_id','physical_instance_id',*seed_keys]},'parent_integrity_sha256':sha(P/'generation_parent_fingerprints.json'),'planned_sha256':sha(H/'plan.jsonl'),'first_matched_plan_receipt_only':True}
        dump(P/'generation_independence.json',report);print('Frozen comparison to 4,300 historical IDs and seed families')
        return
    proof=read(P/'generation_independence.json');assert sha(H/'plan.jsonl')==proof['planned_sha256'] and sha(P/'generation_parent_fingerprints.json')==proof['parent_integrity_sha256']
    old=read(P/'generation_parent_fingerprints.json');now_arrays=set();now_csv=set();triples=set();uids=set()
    for r in plan:
        sid=r['scene_id'];rec=read(H/'receipts'/(sid+'.json'));a='arrays/'+sid+'.npz';c='data/'+sid+'.csv'
        for name in (a,c):
            p=H/name; st=p.stat()
            assert st.st_mtime_ns>(H/'plan.jsonl').stat().st_mtime_ns and st.st_nlink==1 and not p.is_symlink(),name
            st_key=(st.st_dev,st.st_ino);assert st_key not in uids;uids.add(st_key)
        now_arrays.add(rec['sha256'][a]);now_csv.add(rec['sha256'][c])
    from physical_retry import effective
    saved=[effective(r) for r in plan]
    unique={r['scene_seed'] for r in saved}
    assert len(unique)==len(plan) and unique.isdisjoint(old['scene_seeds'])
    out=H/'effective_plan.jsonl';tmp=out.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,sort_keys=True)+chr(10) for r in saved));tmp.replace(out)
    assert len(now_arrays)==len(now_csv)==4300 and now_arrays.isdisjoint(old['array_sha256']) and now_csv.isdisjoint(old['csv_sha256'])
    dump(P/'generation_independence_final.json',dict(plan_sha256=proof['planned_sha256'],old_array_overlap=0,old_csv_overlap=0,v8_array_unique=4300,v8_csv_unique=4300,newly_written_nonlinked_files=len(uids),new_signed_roles=read(H/'audit.json')['role_verification']))
    print('No repeated or previously saved observation files; 8,600 independently written files.')
if __name__=='__main__':main()
