"""Publish the formal generation, split and cache audit."""
import collections,datetime,json,os,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'strict_v1'
def read(p):return json.loads(p.read_text())
def run():
    plans={p.stem:{r['physical_instance_id']:r for line in p.read_text().splitlines() for r in [json.loads(line)]} for p in (root/'plans').glob('*.jsonl')}
    all_rows={k:r for mp in plans.values() for k,r in mp.items()}
    def entries(d):return {p.stem for p in (root/d).glob('*.json')}
    data={p.stem:read(p) for p in (root/'receipts').glob('*.json')};done=set(data)
    if not done<=all_rows.keys():raise ValueError("Receipt outside formal plan")
    groups=collections.defaultdict(lambda:dict(scenes=0,rows=0,standard_quota=0,by_split=collections.Counter(),versions=collections.Counter(),remaining_failure_reasons=collections.Counter()))
    for r in plans['qualified_standard4300'].values():groups[r['model_key']]['standard_quota']+=1
    for f,x in data.items():
        rec=x['plan'];g=groups[rec['model_key']];g['scenes']+=1;g['rows']+=x['dataset']['rows'];g['by_split'][rec['evaluation_splits']['seen_model_scene_holdout']]+=1;g['versions'][x['version']]+=1
        if rec['evaluation_splits']!=all_rows[f]['parent_splits']:raise ValueError("Split drift")
    errs=collections.Counter()
    for p in (root/'errors').glob('*.json'):
        x=read(p);rec=x.get('plan',{});fid=rec.get('physical_instance_id')
        if not fid or fid in done:continue
        e=x['error']
        if 'collision-free samples' in e or 'admissible uniform replacement' in e:c='collision_rejection'
        elif '1% realized mean' in e or 'scene mean' in e:c='frozen_scene_mean'
        elif 'Independent native-cooked geometry collision' in e:c='independent_convex_recheck'
        elif 'hard joint limits' in e:c='joint_limit'
        else:c=e[:130]
        groups[rec['model_key']]['remaining_failure_reasons'][c]+=1;errs[c]+=1
    report=dict(asof_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),eligible_scenes=len(data),total_rows=sum(x['dataset']['rows'] for x in data.values()),unique_models=sum(v['scenes']>0 for v in groups.values()),
       native_replayed_conditions=sum(x['verification']['native_replay'] for x in data.values()),base_receipts=len(entries('base_views_v2')&done),
       official_adapter_receipts=len(entries('adapter_receipts')&done),fast_cache_receipts=len(entries('fast_cache')&done),
       per_plan={name:dict(planned=len(mp),eligible=len(done&mp.keys())) for name,mp in plans.items()},failure_reasons_pending=errs,per_model=groups)
    tmp=root/'.live_status.tmp';tmp.write_text(json.dumps(report,indent=2));os.replace(tmp,root/'live_status.json')
while not (root/'STOP').exists():
    run();time.sleep(20)
