"""Resumable, claim-protected native production of scene and actual-base labels."""
import datetime,fcntl,hashlib,json,os,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from base_inline import verify_serialization
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def store(path,obj):
    temp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");os.replace(temp,path)
def run(args,robot_class,generate,verify,targets):
    code=Path(__file__).parent;root=args.output.parent
    for key in ('scenes','data'):(args.output/key).mkdir(exist_ok=True,parents=True)
    registry=code/'registry.json';models={m['key']:m for m in json.loads(registry.read_text())['models']}
    plans=[]
    for f in ('qualified_pilot430','qualified_standard4300'):
        plans+=[json.loads(s) for s in (root/'plans'/(f+'.jsonl')).read_text().splitlines()]
    anchors=json.loads((root/'plans/legacy_frozen_parent_snapshot.json').read_text())
    seen=set();work=[]
    for row in plans:
        fid=row['physical_instance_id']
        if fid in seen or row['parent_fixed_scene_id'] not in anchors:continue
        errors=root/'errors'/(fid+'.json')
        if not errors.exists() or not any(t in json.loads(errors.read_text()).get('error','') for t in ('50000 fixed-seed proposals','finite pool support')):continue
        seen.add(fid)
        if args.canary and fid!=args.canary:continue
        if not args.canary and int(fid[-8:],16)%args.shards!=args.shard:continue
        work.append(row)
    assert not args.canary or len(work)==1
    active=None;robot=None
    try:
        for row in work:
            if (root/'STOP').exists():break
            fid=row['physical_instance_id'];key=row['model_key']
            receipt=root/'receipts'/(fid+'.json')
            if receipt.exists():continue
            with (root/'claims'/(fid+'.lock')).open('a') as lock:
                try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if receipt.exists():continue
                try:
                    print('START',fid,key,row['instance_index'],flush=True)
                    if key!=active:
                        if robot is not None:robot.close();robot=None
                        active=None;robot=robot_class(models[key]);active=key
                    assert row['production_ready']
                    targets[key]=models[key]['synthetic_error_policy']['model_mean_error_target_mm']
                    report,metadata=generate(robot,row);native=verify(robot,report,metadata)
                    cfgfile=args.output/'scenes'/(fid+'.json');csvfile=args.output/report['csv'];basefile=args.output/(fid+'.npz')
                    cfg=json.loads(cfgfile.read_text())
                    nominal=np.eye(4);nominal[:3,:3]=R.from_quat(np.array(cfg['nominal_base_quaternion_wxyz'])[[1,2,3,0]]).as_matrix();nominal[:3,3]=np.array(cfg['nominal_base_position_scene_mm'])/1000
                    actual=nominal.copy();actual[:3,:3]=R.from_euler('xyz',cfg['installation_euler_scene_deg'],degrees=True).as_matrix()@nominal[:3,:3]
                    actual[:3,3]+=np.array(cfg['installation_translation_scene_mm'])/1000
                    if sha(csvfile)!=report['sha256']:raise ValueError('native export checksum mismatch')
                    checks=verify_serialization(basefile,csvfile,nominal,actual)
                    from independent import validate
                    accepted=validate(robot,csvfile,nominal,actual,report,row)
                    cfg["parent_fixed_scene_id"]=row["parent_fixed_scene_id"]
                    cfg["geometry_sha256"]=robot.collision_geometry_sha256
                    cfg["latent_realization"]="all shared calibration parameters, unknown field, repeat and noise identities fixed at archived parent values; only unsafe commands replaced"
                    store(cfgfile,cfg)
                    if receipt.exists():continue
                    if not (root/'models'/(key+'.json')).exists():store(root/'models'/(key+'.json'),metadata)
                    os.replace(csvfile,root/report['csv']);os.replace(cfgfile,root/'scenes'/cfgfile.name)
                    target=root/'base_views_v2'/basefile.name;os.replace(basefile,target)
                    store(target.with_suffix('.json'),dict(id=fid,source_sha256=report['sha256'],native_conditions=1000,
                        artifact_sha256=sha(target),max_world_part_mm=native['maximum_source_position_difference_mm'],
                        max_world_rotation_part_deg=native['maximum_source_rotation_difference_deg'],max_world_actual_mm=native['maximum_position_difference_mm'],
                        attribution='16 distinct B/J/L/U coalitions computed during native scene generation; closed form checked at all 1000 conditions. Exported observed base labels independently re-read for every row; native source replay on 10 conditions.',
                        **checks))
                    store(root/'accepted'/(fid+'.json'),accepted)
                    store(receipt,dict(acceptance_sha256=sha(root/'accepted'/(fid+'.json')),geometry_sha256=robot.collision_geometry_sha256,plan=row,dataset=report,verification=native,version='strict_v1_anchor031_tail',code_manifest_sha256=sha(code/'SHA256SUMS'),
                          registry_sha256=sha(registry),scene_sha256=sha(root/'scenes'/cfgfile.name),base_view=target.name,
                          completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
                    print('PUBLISHED',fid,key,report['rows'],flush=True)
                except Exception as error:
                    traceback.print_exc()
                    store(root/'errors'/(fid+'.json'),dict(plan=row,error=repr(error),traceback=traceback.format_exc()))
    finally:
        if robot is not None:robot.close()
