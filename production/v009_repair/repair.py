"""Recover quarantined scenes; precompute disjoint higher-index planned scenes during spare capacity."""
import datetime,json,os,time,traceback
from pathlib import Path
from expanded import publish,digest

def run(args,robot_class,generate,verify,targets):
    root=args.output.parent; code=Path(__file__).resolve().parent
    for part in ('data','scenes'):(args.output/part).mkdir(exist_ok=True,parents=True)
    raw=lambda path:json.loads(path.read_text())
    models={m['key']:m for m in raw(code/'registry.json')['models']}
    records={}
    for plan in sorted((root/'plans').glob('qualified_*/scenes.jsonl')):
        for line in plan.read_text().splitlines():
            row=json.loads(line); assert row['production_ready']
            records[row['physical_instance_id']]=row
    assigned={k:v for k,v in records.items() if int(k[-8:],16)%args.shards==args.shard}
    robot=None;active=None;attempted=set()
    try:
        while not (root/'STOP_REPAIR').exists():
            done={p.stem for p in (root/'receipts').glob('*.json')}
            if not (assigned.keys()-done):break
            bad={p.stem for p in (root/'quarantine').glob('phys*.json')}
            claimed=set()
            for logfile in (root/'logs').glob('native*.log'):
                try:
                    with logfile.open('rb') as handle:
                        handle.seek(max(0,logfile.stat().st_size-65536))
                        lines=handle.read().decode(errors='replace').splitlines()
                    starts=[l.split()[1] for l in lines if l.startswith('START phys_')]
                    if starts:claimed.add(starts[-1])
                except FileNotFoundError:pass
            def priority(k):
                r=assigned[k]
                return (k not in bad,r['model_key']!=active,k)
            missing=assigned.keys()-done-attempted-claimed
            if os.getloadavg()[0]>115:
                time.sleep(15);continue
            candidates=sorted((x for x in missing if x in bad or assigned[x]['instance_index']>=45),key=priority)
            if not candidates:
                time.sleep(15);continue
            for fid in candidates[:4]:
                if (root/'receipts'/(fid+'.json')).exists():continue
                rec=assigned[fid];key=rec['model_key']
                print('START',fid,key,rec['instance_index'],flush=True)
                try:
                    if active!=key:
                        if robot is not None:robot.close();robot=None
                        active=None;robot=robot_class(models[key]);active=key
                    targets[key]=models[key]['synthetic_error_policy']['model_mean_error_target_mm']
                    report,metadata=generate(robot,rec)
                    audit=verify(robot,report,metadata)
                    cfg=args.output/'scenes'/(fid+'.json');table=args.output/report['csv']
                    if digest(table)!=report['sha256']:raise ValueError("CSV checksum")
                    if not (root/'receipts'/(fid+'.json')).exists():
                        if not (root/'models'/(key+'.json')).exists():publish(root/'models'/(key+'.json'),metadata)
                        os.replace(table,root/report['csv']);os.replace(cfg,root/'scenes'/cfg.name)
                        receipt=dict(plan=rec,dataset=report,verification=audit,version='v009',code_manifest_sha256=digest(code/'SHA256SUMS'),
                            registry_sha256=digest(code/'registry.json'),scene_sha256=digest(root/'scenes'/cfg.name),
                            completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                        publish(root/'receipts'/(fid+'.json'),receipt)
                        print('PUBLISHED',fid,key,report['rows'],flush=True)
                except Exception as error:
                    attempted.add(fid);traceback.print_exc()
                    publish(root/'repair_attempts'/(fid+'.json'),dict(plan=rec,error=repr(error),traceback=traceback.format_exc()))
    finally:
        if robot is not None:robot.close()
