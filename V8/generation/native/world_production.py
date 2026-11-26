"""Distributed native production with atomic acceptance receipts."""
import fcntl,hashlib,json,os,time,traceback
from pathlib import Path
from independent import validate
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def store(p,x):
    t=p.with_name(f'.{p.name}.{os.getpid()}.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def run(args,robot_class,generate,verify,targets):
    root=args.output;code=Path(__file__).resolve().parent
    for name in ('data','scenes','models','arrays','receipts','errors','claims','logs'):
        (root/name).mkdir(parents=True,exist_ok=True)
    registry={m['key']:m for m in json.loads((code/'registry.json').read_bytes())['models']}
    rows=[json.loads(line) for line in args.plan.read_text().splitlines()]
    rows.sort(key=lambda d:(d['model_key'],d['instance_index']))
    ordinals={k:i for i,k in enumerate(sorted(registry))}
    if args.canary:chosen=[r for r in rows if r['scene_id']==args.canary]
    else:
        # Four shards share a model so Kit need not reload each asset on every worker.
        # After its assigned scenes, an idle shard retries outstanding scenes in
        # a different order. fcntl guards a complete native scene across processes.
        def owner(r):return (4*ordinals[r['model_key']]+r['instance_index']%4)%args.shards
        a=[r for r in rows if owner(r)==args.shard]
        b=[r for r in rows if owner(r)!=args.shard]
        chosen=a+b if args.shard%2==0 else a+b[::-1]
    chosen.sort(key=lambda r: {'train':0,'development':1,'calibration':2,'test':3,'heldout_model':4}[r['role']])
    if not chosen:raise ValueError('No eligible scenes')
    active=None;robot=None
    try:
        for row in chosen:
            if (root/'STOP').exists() or (root/'control'/f'retire_{args.shard}').exists():break
            sid=row['scene_id'];key=row['model_key'];receipt=root/'receipts'/(sid+'.json')
            if receipt.exists():continue
            with (root/'claims'/(sid+'.lock')).open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if receipt.exists():continue
                errpath=root/'errors'/(sid+'.json')
                prior=json.loads(errpath.read_bytes()).get('attempts',0) if errpath.exists() else 0
                if prior>=3 and not (args.canary==sid and os.environ.get('V8_PHYSICAL_RETRY')==sid):continue
                start=time.time()
                try:
                    if active!=key:
                        if robot:robot.close()
                        robot=None;active=None
                        robot=robot_class(registry[key]);active=key
                    targets[key]=registry[key]['synthetic_error_policy']['model_mean_error_target_mm']
                    report,meta=generate(robot,row);meta_file=root/'models'/(key+'.json')
                    with (root/'claims'/(key+'.meta.lock')).open('a') as model_lock:
                        fcntl.flock(model_lock,fcntl.LOCK_EX)
                        if not meta_file.exists():store(meta_file,meta)
                        elif json.loads(meta_file.read_bytes())['asset_sha256']!=meta['asset_sha256']:raise ValueError('Nominal geometry mismatch')
                    native=verify(robot,report,meta)
                    cfgfile=root/'scenes'/(sid+'.json');csvfile=root/report['csv'];npz=root/'arrays'/(sid+'.npz')
                    cfg=json.loads(cfgfile.read_bytes())
                    from scipy.spatial.transform import Rotation
                    import numpy as np
                    nominal=np.eye(4);nominal[:3,3]=np.array(cfg['nominal_base_position_scene_mm'])/1000;nominal[:3,:3]=Rotation.from_quat(np.array(cfg['nominal_base_quaternion_wxyz'])[[1,2,3,0]]).as_matrix()
                    actual=nominal.copy();actual[:3,3]+=np.array(cfg['installation_translation_scene_mm'])/1000
                    ind=validate(robot,csvfile,nominal,actual,report,row)
                    store(receipt,dict(scene_id=sid,model=key,role=row['role'],instance_index=row['instance_index'],rows=report['rows'],frame='world',duration_s=time.time()-start,source_method='native_isaac_physx_and_translation_covariance',native=native,independent_collision=ind,
                        sha256={str(f.relative_to(root)):sha(f) for f in (cfgfile,csvfile,npz,meta_file)}))
                    if (root/'control').is_dir():
                        store(root/'control'/f'warm_{args.shard}.json',dict(scene_id=sid,pid=os.getpid(),accepted_unix=time.time()))
                    err=root/'errors'/(sid+'.json')
                    if err.exists():err.rename(root/'logs'/(sid+'.recovered.'+str(time.time_ns())+'.json'))
                    print('ACCEPTED',sid,key,row['role'],report['rows'],round(time.time()-start,2),flush=True)
                except Exception as exc:
                    store(root/'errors'/(sid+'.json'),dict(scene=sid,model=key,role=row['role'],attempts=prior+1,exception=repr(exc),trace=traceback.format_exc()))
                    print('REJECTED',sid,key,repr(exc),flush=True)
    finally:
        if robot:robot.close()

