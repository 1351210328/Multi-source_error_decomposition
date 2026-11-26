"""Independently audit every new local installation, timestamp, joint bounds, counterfactual labels and row identities."""
import json,hashlib,csv
from pathlib import Path
from collections import Counter
import argparse
import numpy as np
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()
def save(p,d):
    temp=p.with_suffix('.new');temp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');temp.replace(p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('role',choices=['development','test','all']);arg=ap.parse_args()
    plan=[json.loads(l) for l in (H/'plan.jsonl').read_text().splitlines()]
    d=read(H/'DESIGN.json');assert all(sha(H/k)==v for k,v in d['files'].items())
    files=[]
    for row in plan:
        if arg.role not in ('all',row['role']):continue
        sid=row['scene_id'];rp=H/'receipts'/(sid+'.json');r=read(rp)
        assert r['native']['native_replay']==1000 and r['independent_collision']['status']=='accepted'
        assert r['frame']=='world' and (r['scene_id'],r['model'],r['role'])==(sid,row['model'],row['role'])
        assert rp.stat().st_mtime_ns>(H/'DESIGN.json').stat().st_mtime_ns
        for path,sh in r['sha256'].items():assert sha(H/path)==sh
        m=read(H/'scenes'/(sid+'.json'));sp=m['pose_sampling']
        assert m['nominal_base_position_scene_mm']==[0,0,0] and m['nominal_base_quaternion_wxyz']==[1,0,0,0]
        assert 'installation_euler_scene_deg' not in m and 'installation_rotation_wxyz' not in m
        with np.load(H/'arrays'/(sid+'.npz')) as z:
            q=z['q_cmd_deg'];delta=np.abs(q-np.array(sp['anchor_deg']));half=np.array(sp['halfwidth_deg'])
            assert q.shape==(200,6) and len(np.unique(q,axis=0))==200
            assert np.max(delta-half)<1e-4 and np.all(q.std(0)>1.)
            lo,hi=np.asarray(sp['joint_ranges_deg']).T
            assert np.max(lo-q)<1e-4 and np.max(q-hi)<1e-4
            role=row['role'];rp0=z['row_pose'];rm=z['row_mass'];rr=z['row_repeat'];n=len(rp0);assert n==r['rows']
            assert len(np.unique(np.c_[rp0,rm,rr],axis=0))==n
            np.testing.assert_array_equal(np.bincount(5*rp0.astype(int)+rm).reshape(200,5),np.tile(z['repeats'][:,None],(1,5)))
            pos=z['counterfactual_position_mm'];ori=z['counterfactual_rotvec_deg']
            posclose=float(np.max(np.abs(z['source_position_mm'][:,:,:3].sum(2)-(pos[:,:,7]-pos[:,:,0]))))
            angclose=float(np.max(np.abs(z['source_orientation_deg'][:,:,:3].sum(2)-ori[:,:,7])))
            assert max(posclose,angclose)<1e-7 and np.all(z['source_orientation_deg'][:,:,0]==0.)
            assert z['observed_position_mm'].shape==(n,3)
            assert np.all(np.isfinite(z['observed_position_mm']))
            info=dict(scene_id=sid,role=role,model=row['model'],rows=n,recsha=sha(rp),
                anchor_deg=sp['anchor_deg'],local_halfwidth_deg=half.tolist(),extents_deg=np.ptp(q,axis=0).tolist(),
                position_closure_mm=posclose,rotation_closure_degree=angclose)
        files.append(info)
    assert len(files)==(24 if arg.role=='all' else 12)
    group=Counter((x['role'],x['model']) for x in files);assert all(v==2 for v in group.values())
    out=dict(mode=arg.role,installations=len(files),counts_by_robot={k:dict(Counter(x['model'] for x in files if x['role']==k)) for k in sorted({f['role'] for f in files})},
        native_replays=len(files)*1000,world_only=True,position_closure_mm=max(f['position_closure_mm'] for f in files),
        unique_measurements=sum(f['rows'] for f in files),physical_ids=[x['scene_id'] for x in files],files=files,design_sha=sha(H/'DESIGN.json'),audit_sha=sha(Path(__file__)))
    f=H/('COMPLETE.json' if arg.role=='all' else arg.role+'_READY.json');save(f,out)
    print(arg.role,out['installations'],out['unique_measurements'],flush=True)
if __name__=='__main__':main()

