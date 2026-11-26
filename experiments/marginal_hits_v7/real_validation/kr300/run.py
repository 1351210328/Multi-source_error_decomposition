"""Replay the pre-registered KR300 test against the released V7 on fixed public inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
BASE=ROOT/'experiments/source_refinement_v3/external'
V7=ROOT/'experiments/marginal_hits_v7'
V6=ROOT/'experiments/source_identification_v6'
sys.path[:0]=[str(ROOT),str(BASE)]
from experiments.marginal_hits_v7.predict_world import load_predictor
from experiments.world_sources_v4.predict_world import world_inputs
from inference.predict import FrozenScenePredictor
from kr300 import sha,stable,data
from protocol import query_ids,choose_support,pair_ids
from score_external import validate_inputs

def read(p):return json.loads(p.read_bytes())
def write(p,d):
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False,indent=2)+'\n');tmp.replace(p)

LOCAL_MODES = ('local_known', 'local_masked', 'local_unlabelled', 'middle_mass_transfer')

def local_tasks():
    tasks=read(BASE/'tasks.json')
    return {key: task for key,task in tasks.items() if task['mode'] in LOCAL_MODES}

def require_same_workspace(db,workspace,support,query):
    if not np.all(db['ws'][support]==workspace) or not np.all(db['ws'][query]==workspace):
        raise ValueError('Every support and query must come from the declared workspace')

def checked_models():
    torch.set_num_threads(1)
    current=load_predictor()
    spec=read(V6/'release.json');ck=ROOT/spec['checkpoint']
    if sha(ck)!=spec['checkpoint_sha256']:raise ValueError('unregistered V6')
    lock=read(V6/'evaluation/lock.json');code=ROOT/spec['code_dir']
    for s in code.glob('*.py'):
        if sha(s)!=lock['checksums'][str(s.resolve())]:raise ValueError('V6 source mismatch')
    return current,FrozenScenePredictor(ck,code)

def init():
    global DB,MODELS,TASK,PROT
    DB=data();MODELS=checked_models();TASK=local_tasks();PROT=sha(HERE/'protocol.json')

def run(key):
    if key not in TASK:raise ValueError('Task outside local evaluation protocol')
    dest=HERE/'cells'/(key+'.npz')
    if dest.exists():
        with np.load(dest) as a:
            if str(a['protocol_sha'])!=PROT:raise ValueError('Run identity mismatch')
        return key
    it=TASK[key];db=DB
    w,m,b,s=(it[k] for k in ('workspace','mode','budget','seed'))
    sup=np.array(it['support_ids']);ids=query_ids(db,w,m)
    if not np.array_equal(sup,choose_support(db,w,b,s,m)) or stable(*map(int,ids))!=it['query_sha256']:raise ValueError('Different original support or query')
    require_same_workspace(db,w,sup,ids)
    if set(db['group'][sup]).intersection(db['group'][ids]):raise ValueError('Training overlap')
    public=deepcopy(validate_inputs(db,sup,ids,m))
    cs=public['scene']['coordinate_system']
    if cs['output_frame']!='actual_base':raise ValueError('unexpected original declaration')
    # User-authorized data-local world convention. Numerical coordinates and nominal geometry pass through verbatim.
    cs['output_frame']='world'
    cs['scene_frame']=dict(cs['scene_frame'],datum='fixed published KR300 measurement coordinates, used as dataset-local world')
    pub=world_inputs(public)
    nets=MODELS
    with torch.inference_mode():
        caches=[net.condition(dict(pub,query=[])) for net in nets]
        totals=[];sources=[];mx=0.
        for start in range(0,len(ids),320):
            sub=dict(pub,query=pub['query'][start:start+320])
            a,b0=[net.predict(sub,support_cache=c) for net,c in zip(nets,caches)]
            get=lambda d:np.array([q['total']['position_mean_mm']+q['total']['orientation_rotvec_deg'] for q in d['query']])
            vnew=get(a);vold=get(b0)
            if not np.array_equal(vnew,vold):raise ArithmeticError('V7/V6 public six-dimensional total changed')
            names=list(a['query'][0]['contributions'])
            parts=np.asarray([[v['contributions'][k]['position_mean_mm']+v['contributions'][k]['orientation_rotvec_deg'] for k in names] for v in a['query']])
            if not np.isfinite(parts).all():raise ArithmeticError('nonfinite source prediction')
            mx=max(mx,float(abs(parts.sum(1)-vnew).max()))
            totals.append(vnew);sources.append(parts)
        if mx>5e-5:raise ArithmeticError('source closure')
    total=np.concatenate(totals);parts=np.concatenate(sources);truth=db['observed'][ids]-db['nominal'][ids]
    prevdir=BASE/'scores'/key;archive=prevdir/'candidate.npz'
    if sha(archive)!=read(prevdir/'finished.json')['method_files']['candidate']:raise ValueError('Changed historic output')
    with np.load(archive) as old:
        if not np.array_equal(old['ids'],ids) or not np.array_equal(old['support'],sup):raise ValueError('data replay mismatch')
        predecessor=old['pred'][:,:3]
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,support=sup,ids=ids,query_groups=db['group'][ids],masses=db['mass'][ids],truth=truth,total=total,source_order=names,parts=parts,old_v3=predecessor,exact_all_v7_v6=True,max_abs_closure=mx,protocol_sha=PROT)
    tmp.replace(dest);return key

def protocol():
    tasks=local_tasks();assert len(tasks)==2*len(LOCAL_MODES)*4*5
    origin=read(BASE/'data_origin.json')
    for k,meta in origin['data_files'].items():
        if sha(BASE/'raw'/k)!=meta['sha256']:raise ValueError('changed original')
    return dict(checkpoint=read(V7/'release.json')['checkpoint_sha256'],v7_lock=sha(V7/'bounded_field/release/lock.json'),v6_checkpoint=read(V6/'release.json')['checkpoint_sha256'],datasets=origin['dataset_doi'],origin_manifest_sha256=sha(BASE/'data_origin.json'),tasks_sha256=sha(BASE/'tasks.json'),bench_sha256=sha(Path(__file__)),protocol_files={k:sha(BASE/k) for k in ('kr300.py','protocol.py','score_external.py','summarize.py','frozen_protocol.json')},cell_count=len(tasks),modes=LOCAL_MODES,frame='Published positions and nominal TCP use their existing shared numeric coordinates as a dataset-local fixed world; identity nominal mount, no estimated external-world registration. All numeric fields kept intact. Support and query records must have the same source workspace as each other.',measured='laser-tracker reflector XYZ only; nominal TCP and attitude computed with author kinematics and tool; true total XYZ is measured minus nominal. No measured source labels or orientations.',scoring='original group-balanced XYZ MAE and measured exact-pose paired displacement difference vector RMSE. Equal over 5 fixed support repetitions; middle-mass transfer scores the withheld middle mass; other local conditions score all eligible masses and the 4 to 120 kg pairs.',score_public='V7 deployment predictor with world normalization, public input checking and conditioning cache; every query also run through frozen V6 under identical inputs; legacy V3 predictions only consulted after V7 inference for comparison.')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=12);ap.add_argument('--smoke',action='store_true');opt=ap.parse_args()
    (HERE/'cells').mkdir(exist_ok=True);spec=protocol();path=HERE/'protocol.json'
    if path.exists() and read(path)!=spec:raise RuntimeError('precommitted protocol changed')
    write(path,spec)
    keys=list(local_tasks())
    if opt.smoke:init();print(run('w1_local_known_n64_s17'));return
    with ProcessPoolExecutor(opt.workers,initializer=init) as pool:
        for i,_ in enumerate(pool.map(run,keys),1):
            if i%20==0:print(i,'/',len(keys),flush=True)
if __name__=='__main__':main()

