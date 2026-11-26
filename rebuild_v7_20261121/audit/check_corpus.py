"""Independently verify accepted records, gauge, pose/mass/repeat coverage and role separation."""
import argparse,csv,hashlib,json,os
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent;P=H.parent;G=P/'generation'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def one(r):
    sid=r['scene_id'];p=G/'receipts'/(sid+'.json');rc=json.loads(p.read_bytes())
    if (rc['scene_id'],rc['model'],rc['role'],rc['frame'])!=(sid,r['model'],r['role'],'world'):raise ValueError('identity')
    if 'accepted'!=rc['independent_collision']['status'] or rc['native']['native_replay']!=1000:raise ValueError('independent or native verification failed')
    for name,digest in rc['sha256'].items():
        if sha(G/name)!=digest:raise ValueError('content changed: '+name)
    meta=json.loads((G/'scenes'/(sid+'.json')).read_text())
    if not np.array_equal(meta['nominal_base_position_scene_mm'], [0,0,0]) or not np.array_equal(meta['nominal_base_quaternion_wxyz'], [1,0,0,0]):raise ValueError('Nominal base differs from fixed world identity')
    if any(k in meta for k in ('installation_euler_scene_deg','installation_rotation_wxyz','mount_yaw','joint1_original_bias')):raise ValueError('Label outside declared gauge')
    with (G/'data'/(sid+'.csv')).open() as file:
        headers=next(csv.reader(file))
        if any('installation_euler' in k or 'installation_rotation' in k for k in headers):raise ValueError('saved obsolete label')
    with np.load(G/'arrays'/(sid+'.npz'),allow_pickle=False) as a:
        p8=a['counterfactual_position_mm'];r8=a['counterfactual_rotvec_deg'];src=a['source_position_mm'];ori=a['source_orientation_deg']
        pose=a['row_pose'];mass=a['row_mass'];rep=a['row_repeat'];repeat=a['repeats'];n=rc['rows']
        if n!=len(pose) or len(np.unique(np.column_stack((pose,mass,rep)),axis=0))!=n:raise ValueError('duplicate row')
        if not np.array_equal(np.bincount(5*pose.astype(int)+mass).reshape(200,5),np.tile(repeat[:,None],(1,5))):raise ValueError('pose and mass coverage')
        def peak(x):return float(np.max(np.abs(x)))
        err=[peak(p8[:,:,1::2]-p8[:,:,::2]-np.asarray(meta['installation_translation_scene_mm'])),
             peak(r8[:,:,1::2]-r8[:,:,::2]),peak(src[:,:,0]-np.asarray(meta['installation_translation_scene_mm'])),
             peak(ori[:,:,0]),peak(src[:,:,:3].sum(2)-(p8[:,:,7]-p8[:,:,0])),peak(ori[:,:,:3].sum(2)-r8[:,:,7])]
        if max(err)>2e-7:raise ArithmeticError((sid,err))
        q=a['q_cmd_deg'];tcp=a['target_position_mm'];quat=a['target_quat_wxyz'];obs=a['observed_position_mm']
        if not all(np.isfinite(x).all() for x in (q,tcp,quat,obs,src,ori,p8,r8,a['observed_quat_wxyz'])):raise ValueError('nonfinite public observation')
        if np.max(np.abs(np.linalg.norm(quat,axis=1)-1))>1e-6:raise ValueError('invalid command orientation')
    return sid,r['model'],r['role'],n,err,sha(p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--workers',type=int,default=12);args=ap.parse_args()
    plan=[json.loads(x) for x in (G/'plan.jsonl').read_text().splitlines()]
    if args.pilot:plan=[next(r for r in plan if (G/'receipts'/(r['scene_id']+'.json')).is_file())]
    with ProcessPoolExecutor(args.workers) as pool: rows=list(pool.map(one,plan,chunksize=2))
    n=Counter();rr=Counter();models=defaultdict(set)
    for sid,model,role,num,err,hash0 in rows:
        n[role]+=1;rr[role]+=num;models[role].add(model)
    if not args.pilot:
        stamp=(P.parent/'snapshots/V7_adopted_20261121/COMPLETE.json').stat().st_mtime
        earliest=min((G/'receipts'/(r[0]+'.json')).stat().st_mtime for r in rows)
        if earliest<stamp:raise ArithmeticError('Formal receipts must follow full predecessor archive')
    if not args.pilot and (set(models['train'])&set(models['heldout_model']) or (n!=dict(train=2590,development=370,calibration=370,test=370,heldout_model=600))):raise ArithmeticError('Split violation')
    out={'mode':'pilot' if args.pilot else 'full','installs':n,'rows':rr,'all_rows':sum(rr.values()),'models':{k:sorted(v) for k,v in models.items()},'max_errors':np.max([r[4] for r in rows],axis=0).tolist(),'max_errors_order':['translation switch mm','angle switch degrees','installation label mm','installation angle degrees','mechanical position closure mm','mechanical angle closure degrees'],'receipt_sha256':{r[0]:r[5] for r in rows}}
    f=H/('pilot_validation.json' if args.pilot else 'complete_validation.json');tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(f)
    print(f,n,rr,flush=True)
if __name__=='__main__':main()

