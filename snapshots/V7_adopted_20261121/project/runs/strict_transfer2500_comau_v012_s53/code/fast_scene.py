"""Dynamically sample official support/query episodes from fingerprinted per-scene binary tables."""
import csv,fcntl,hashlib,importlib.util,io,json,os,re
from functools import lru_cache
from pathlib import Path
import numpy as np

DEFAULT_ROOT=Path(__file__).resolve().parent
if DEFAULT_ROOT.name.startswith(('v012_','v017_')):DEFAULT_ROOT=DEFAULT_ROOT.parent
VERSION='official_scene_numeric_rows_v1'
def stamp(p):
    s=p.stat();return str(p),s.st_size,s.st_mtime_ns
def sha(blob):return hashlib.sha256(blob).hexdigest()
@lru_cache(maxsize=128)
def json_at(s):
    return json.loads(Path(s[0]).read_bytes())
def read(p):return json_at(stamp(p))
@lru_cache(maxsize=4)
def adapter(root):
    path=next(path for parent in root.parents for path in (parent/'sources').glob('*/任务数据适配/build_tasks.py'))
    spec=importlib.util.spec_from_file_location('dataset_official_build_tasks',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module,sha(path.read_bytes())
def safe_id(s):
    if not re.fullmatch(r'phys_[0-9a-f]{64}',s):raise ValueError('Invalid physics ID')
def ensure_cache(scene,root=None):
    root=Path(root or DEFAULT_ROOT).resolve();safe_id(scene)
    header=root/'fast_cache'/(scene+'.json')
    seal=read(root/'receipts'/(scene+'.json'));dataset=seal['dataset']
    if dataset['scene_id']!=scene or dataset['csv']!=f'data/{scene}.csv':raise ValueError("Receipt refers to different physical object")
    official,toolhash=adapter(root)
    if header.exists():return header
    with (root/'fast_cache'/(scene+'.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if header.exists():return header
        modelkey=dataset['robot_model'];model=read(root/'models'/(modelkey+'.json'))
        src=root/dataset['csv']
        cfg,_,rows,by_pose,loads=official.read_scene(root,root/'scenes'/(scene+'.json'),{modelkey:model})
        if cfg['data_sha256']!=dataset['sha256']:raise ValueError("Native and official adapter CSV hashes differ")
        groups=official.pose_groups(rows,by_pose,.5)
        fields=[k for k in rows[0] if k not in ('sample_id','scene_id','robot_model','pose_id')]
        count=len(rows);data=np.empty((count,len(fields)),dtype=np.float64)
        pose=np.empty(count,dtype=np.int16);mass=np.empty(count,dtype=np.int8);rep=np.empty(count,dtype=np.int8)
        load_values=np.array(sorted(loads))
        for i,row in enumerate(rows):
            data[i]=[float(row[k]) for k in fields]
            pi=int(row['pose_id'][1:])-1;mi=int(np.argmin(abs(load_values-float(row['payload_mass_kg']))));ri=int(row['repeat_id'])-1
            if row['scene_id']!=scene or row['robot_model']!=modelkey or row['sample_id']!=f'{scene}_p{pi+1:03d}_m{mi}_r{ri+1}' or relerr(load_values[mi],float(row['payload_mass_kg']))>1e-9:raise ValueError('Unexpected sample identity or mass grid')
            pose[i]=pi;mass[i]=mi;rep[i]=ri
        cluster=np.zeros(len(by_pose),dtype=np.int16)
        for g,poses in enumerate(groups):
            for p in poses:cluster[int(p[1:])-1]=g
        artifact=header.with_suffix('.npz');tmp=artifact.with_suffix('.npz.tmp')
        with tmp.open('wb') as handle:
            np.savez_compressed(handle,values=data,fields=np.array(fields),pose=pose,mass=mass,repeat=rep,
              group_by_pose=cluster,load_values=load_values,com_flange_mm=np.asarray([loads[k]['com_flange_mm'] for k in load_values]),
              scene=np.array(scene),source=np.array(dataset['sha256']),schema=np.array(VERSION))
        os.replace(tmp,artifact)
        s=src.stat()
        report=dict(physical_id=scene,schema=VERSION,source_sha256=dataset['sha256'],source_size=s.st_size,
          source_mtime_ns=s.st_mtime_ns,artifact_sha256=sha(artifact.read_bytes()),adapter_sha256=toolhash,
          scene_config_sha256=sha((root/'scenes'/(scene+'.json')).read_bytes()),rows=count,near_deg=.5,pose_groups=len(groups))
        tmp=header.with_suffix('.json.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');os.replace(tmp,header)
    return header

def relerr(a,b):return abs(a-b)/max(1.,abs(b))
class Rows:
    def __init__(self,scene,model,a):
        self.scene=scene;self.model=model
        self.data=a['values'];self.pose=a['pose'];self.mass=a['mass'];self.repeat=a['repeat']
        self.fields=a['fields'].tolist();self.cols={key:i for i,key in enumerate(self.fields)}
        self.angles=[self.cols[f'joint_angle_ideal_{k}_deg'] for k in range(1,7)]
    def __len__(self):return len(self.pose)
    def identifiers(self,i):
        p=f'p{int(self.pose[i])+1:03d}'
        return f'{self.scene}_{p}_m{int(self.mass[i])}_r{int(self.repeat[i])+1}',p
    def identity(self,i):
        sid,p=self.identifiers(i)
        return sid,p,int(self.repeat[i]),self.model,self.data[i,self.angles]
    def __getitem__(self,i):
        sid,p=self.identifiers(i)
        r=dict(zip(self.fields,self.data[i]))
        r.update(sample_id=sid,pose_id=p,scene_id=self.scene,robot_model=self.model)
        return r

class Identity:
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):return self.rows.identity(i)

class Scene:
    def __init__(self,root,scene,frame,official,raw,groups,split):
        self.root=root;self.scene=scene;self.frame=frame;self.official=official;self.raw=raw;self.groups=groups;self.split=split
    def sample_task(self,n_support=8,n_query=4,seed=20261117,episode=0,profile='mixed',missing_rate=.5,support_poses=None):
        from task_frame_adapter import adapt_task
        task=self.official.make_task(self.raw,self.groups,self.split,seed,n_support,n_query,episode,profile,missing_rate,support_poses=support_poses)
        return adapt_task(task,self.frame,root=self.root)

@lru_cache(maxsize=24)
def _hydrate(root,scene,head,artifact,source,scene_stamp):
    meta=json_at(head);official,toolhash=adapter(root);seal=read(root/'receipts'/(scene+'.json'));d=seal['dataset']
    if meta['schema']!=VERSION or meta['physical_id']!=scene or meta['source_sha256']!=d['sha256'] or meta['adapter_sha256']!=toolhash:raise ValueError('Cache receipt differs')
    if (meta['source_size'],meta['source_mtime_ns'])!=source[1:] and sha(Path(source[0]).read_bytes())!=d['sha256']:raise ValueError('Source CSV changed')
    cfg_bytes=Path(scene_stamp[0]).read_bytes()
    if sha(cfg_bytes)!=meta['scene_config_sha256']:raise ValueError('Scene configuration changed')
    blob=Path(artifact[0]).read_bytes()
    if sha(blob)!=meta['artifact_sha256']:raise ValueError('Binary cache checksum differs')
    with np.load(io.BytesIO(blob),allow_pickle=False) as handle:a={k:handle[k] for k in handle.files}
    if str(a['source'])!=d['sha256'] or str(a['scene'])!=scene or str(a['schema'])!=VERSION:raise ValueError('Binary cache identity differs')
    model=read(root/'models'/(d['robot_model']+'.json'))
    rows=Rows(scene,d['robot_model'],a)
    pools={};groups=[[] for _ in range(int(a['group_by_pose'].max())+1)]
    masses=[float(m) for m in a['load_values']]
    for p,g in enumerate(a['group_by_pose']):groups[int(g)].append(f'p{p+1:03d}')
    for i,(p,m) in enumerate(zip(rows.pose,rows.mass)):
        pools.setdefault(f'p{int(p)+1:03d}',{}).setdefault(masses[int(m)],[]).append(i)
    loads={m:dict(mass_kg=m,com_flange_mm=c.tolist()) for m,c in zip(masses,a['com_flange_mm'])}
    return official,(json.loads(cfg_bytes),model,rows,pools,loads),groups,seal['plan']['evaluation_splits']['seen_model_scene_holdout']
def _data(scene,root):
    header=ensure_cache(scene,root)
    return _hydrate(root,scene,stamp(header),stamp(header.with_suffix('.npz')),stamp(root/'data'/(scene+'.csv')),stamp(root/'scenes'/(scene+'.json')))
def verified_identities(scene,root=None):
    root=Path(root or DEFAULT_ROOT).resolve()
    return Identity(_data(scene,root)[1][2])
def load_scene(physical_id,frame='scene',root=None):
    if frame not in ('scene','actual_base'):raise ValueError("Unknown coordinate view")
    root=Path(root or DEFAULT_ROOT).resolve()
    if frame=='actual_base' and not (root/'base_views_v2'/(physical_id+'.json')).exists():raise FileNotFoundError(f'Base validation receipt pending: {physical_id}')
    official,raw,groups,split=_data(physical_id,root)
    return Scene(root,physical_id,frame,official,raw,groups,split)
