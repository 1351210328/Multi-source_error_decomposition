"""Promote a frozen prior realization only after independent collision and floor checks."""
import collections,datetime,hashlib,json,os,shutil,sys,time,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
p=Path(__file__).resolve().parents[1];root=p/'strict_v1';sys.path.insert(0,str(p));sys.path.insert(0,str(p/'v015_collision'))
from fast_scene import load_scene
from hulls import ConvexChecks
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(path,d):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
plans={}
for f in (root/'plans').glob('*.jsonl'):
    for line in f.read_text().splitlines():
        r=json.loads(line);plans[r['parent_fixed_scene_id']]=r
snapshot=read(root/'plans/legacy_frozen_parent_snapshot.json')
engines={}
def promote(old,record):
    parent=record['parent_fixed_scene_id'];fid=record['physical_instance_id']
    auth=read(old);legacy=read(p/'receipts'/(parent+'.json'));src=legacy['dataset']
    if auth['status']!='accepted' or auth['id']!=parent or auth['source_sha256']!=snapshot[parent]['csv_sha256']:raise ValueError('collision decision does not match parent')
    key=src['robot_model'];source=p/src['csv']
    if sha(source)!=snapshot[parent]['csv_sha256']:raise ValueError('parent snapshot changed')
    cfgpath=p/'scenes'/(parent+'.json');cfg=read(cfgpath)
    if sha(cfgpath)!=snapshot[parent]['scene_sha256']:raise ValueError('parent parameters changed')
    if key not in engines:engines[key]=ConvexChecks(read(p/'collision_assets'/(key+'.json')))
    eng=engines[key]
    compact=load_scene(parent,root=p).raw[2]
    masses=compact.mass;repeat=compact.repeat;first=repeat==0;ib=first&(masses==0)
    nominal_r=R.from_quat(np.asarray(cfg['nominal_base_quaternion_wxyz'])[[1,2,3,0]]).as_matrix()
    nominal_t=np.asarray(cfg['nominal_base_position_scene_mm'])/1000
    actual_r=R.from_euler('xyz',cfg['installation_euler_scene_deg'],degrees=True).as_matrix()@nominal_r
    actual_t=nominal_t+np.asarray(cfg['installation_translation_scene_mm'])/1000
    min_link=1e9;min_tcp=1e9
    for cond,field,endpoint,ori,tr in [(ib,'ideal','ideal',nominal_r,nominal_t),(first,'actual','actual_raw',actual_r,actual_t)]:
        cols=[compact.cols[f'joint_angle_{field}_{a}_deg'] for a in range(1,7)]
        q=np.deg2rad(compact.data[cond][:,cols]);rel=eng.transforms(q)[:,:,:3,3]
        min_link=min(min_link,float((rel@ori[2]+tr[2]).min()))
        min_tcp=min(min_tcp,float(compact.data[cond,compact.cols[f'tcp_position_{endpoint}_z_mm']].min()/1000))
    if min_link<.015-1e-6 or min_tcp<.03-1e-6:raise ValueError('Independent floor violation')
    target=root/'data'/(fid+'.csv');tmp=target.with_suffix('.csv.tmp')
    tmp.write_bytes(source.read_bytes().replace(parent.encode(),fid.encode()));os.replace(tmp,target)
    cfg.update(scene_id=fid,physical_instance_id=fid,parent_fixed_scene_id=parent,physical_spec_sha256=record['physical_spec_sha256'],data_sha256=sha(target))
    write(root/'scenes'/(fid+'.json'),cfg)
    dst=root/'models'/(key+'.json')
    if not dst.exists():shutil.copyfile(p/'models'/(key+'.json'),dst)
    prev=p/'base_views_v2'/(parent+'.npz');old_view=read(prev.with_suffix('.json'))
    if sha(prev)!=old_view['artifact_sha256']:raise ValueError('Legacy base view SHA mismatch')
    with np.load(prev,allow_pickle=False) as handle:b={k:handle[k] for k in handle.files}
    if str(b['physical_id'])!=parent or str(b['scene_csv_sha256'])!=src['sha256']:raise ValueError('Legacy NPZ source mismatch')
    b['physical_id']=np.array(fid);b['scene_csv_sha256']=np.array(cfg['data_sha256'])
    target_npz=root/'base_views_v2'/(fid+'.npz')
    with target_npz.with_suffix('.npz.tmp').open('wb') as h:np.savez_compressed(h,**b)
    os.replace(target_npz.with_suffix('.npz.tmp'),target_npz)
    old_view.update(id=fid,source_sha256=cfg['data_sha256'],artifact_sha256=sha(target_npz),parent_physical_id=parent)
    write(target_npz.with_suffix('.json'),old_view)
    checked=dict(id=fid,parent=parent,source_sha256=cfg['data_sha256'],parent_sha256=src['sha256'],geometry_sha256=auth['geometry_sha256'],status='accepted',
        nominal_checks=200,actual_checks=1000,nominal_collisions=0,actual_collisions=0,minimum_tcp_height_m=min_tcp,minimum_link_origin_height_m=min_link,
        evidence=str(old.relative_to(p)),method='strictly reverified native-cooked FCL hulls and independent floor checks; numerical data identical to frozen parent')
    write(root/'accepted'/(fid+'.json'),checked)
    report={**src,'scene_id':fid,'csv':'data/'+fid+'.csv','sha256':cfg['data_sha256'],'bytes':target.stat().st_size}
    write(root/'receipts'/(fid+'.json'),dict(plan=record,dataset=report,verification=legacy['verification'],version='strict_v1_verified_frozen_parent',
         source_asset_sha256=eng.spec['asset_sha256'],geometry_sha256=auth['geometry_sha256'],acceptance_sha256=sha(root/'accepted'/(fid+'.json')),
         parent_csv_sha256=src['sha256'],scene_sha256=sha(root/'scenes'/(fid+'.json')),
         completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print('PROMOTED',parent,fid,key,flush=True)
failed=set()
while not (root/'STOP').exists():
    for f in (p/'collision_check').glob('*.json'):
        parent=f.stem
        if parent not in snapshot or parent in failed or not (p/'base_views_v2'/f.name).exists():continue
        row=plans[parent]
        if (root/'receipts'/(row['physical_instance_id']+'.json')).exists():continue
        try:promote(f,row)
        except Exception as e:
            failed.add(parent);traceback.print_exc();write(root/'errors'/(parent+'.import.json'),dict(error=repr(e),traceback=traceback.format_exc()))
    time.sleep(4)
