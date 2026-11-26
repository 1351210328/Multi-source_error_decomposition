"""Strict virtual development only. Balanced support/query design and provided-field interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import torch
from support_design import SupportPanel

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SEEDS=(17,29,41,53,67)
BUDGETS=(8,16,32,64)
RATIOS=(1,2,4)
MODES=('hidden','known_mass','known_joints','both')
STATE={}


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def atomic(path,obj):
    tmp=Path(str(path)+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
    os.replace(tmp,path)


def init(cfg):
    torch.set_num_threads(1)
    sys.path.insert(0,cfg['model_dir'])
    from model import SceneModel
    from fast_scene import load_scene
    from virtual_metrics import score
    ckpt=torch.load(cfg['checkpoint'],weights_only=True,map_location='cpu')
    net=SceneModel(**ckpt.get('model_kwargs',{})).eval()
    net.load_state_dict(ckpt.get('state_dict',ckpt),strict=True)
    STATE.update(cfg=cfg,model=net,load=load_scene,score=score)


@torch.no_grad()
def run_cell(spec):
    cfg=STATE['cfg']
    sid,robot,seed=spec
    path=Path(cfg['output'])/f'{sid}.s{seed}.json'
    if path.exists():
        if len(json.loads(path.read_bytes())['rows'])!=48:raise ValueError('Incomplete receipt')
        return
    scene=STATE['load'](sid,frame=cfg['frame'],root=Path(cfg['physical_root']))
    panel=SupportPanel(scene,seed,cfg['queries'])
    rows=[]
    for n in BUDGETS:
        for ratio in RATIOS:
            for mode in MODES:
                task,audit=panel.make(n,ratio,mode)
                out=STATE['model'](task['inputs'],return_diagnostics=True)
                d=out['diagnostics']
                met=STATE['score'](task,out,include_completion=True,strict=True)
                if len(rows)%4 and audit['support_sha256']!=rows[-1]['support_sha256']:
                    raise ValueError('Information interventions changed support records')
                if rows and audit['query_sha256']!=rows[0]['query_sha256']:
                    raise ValueError('Support conditions changed query records')
                rows.append(dict(budget=n,per_pose=ratio,intervention=mode,**audit,
                    physical_rank=int(d['physical_local_rank']),free_parameters=int(d['unknown_parameter_count']),
                    condition_number=d['retained_condition_number'],nullity=int(d['unknown_parameter_count']-d['physical_local_rank']),
                    metrics=met))
    atomic(path,dict(scene=sid,model=robot,seed=seed,frame=cfg['frame'],rows=rows))
    return sid,seed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cohort',type=Path,default=ROOT/'manifests/strict_stage1.json')
    ap.add_argument('--model-dir',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--scenes',type=int,default=8)
    ap.add_argument('--queries',type=int,default=16)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--frame',choices=('scene','actual_base'),default='scene')
    args=ap.parse_args()
    os.environ['OMP_NUM_THREADS']='1'
    sys.path.insert(0,str(args.model_dir.resolve()))
    from cohort import stratified
    cohort=json.loads(args.cohort.read_bytes())
    if not cohort.get('collision_audited'):raise ValueError('Strict collision cohort required')
    ids=stratified(cohort['entries'],'development',args.scenes,20261118)
    if len(ids)!=args.scenes:raise ValueError('Insufficient strict development installations')
    args.output.mkdir(parents=True,exist_ok=True)
    cfg={'model_dir':str(args.model_dir.resolve()),'checkpoint':str(args.checkpoint.resolve()),
         'output':str(args.output.resolve()),'cohort':str(args.cohort.resolve()),'cohort_sha256':hashfile(args.cohort),
         'checkpoint_sha256':hashfile(args.checkpoint),'frame':args.frame,'queries':args.queries,
         'source_sha256':{p.name:hashfile(p) for p in args.model_dir.glob('*.py')},'study_source_sha256':{p.name:hashfile(p) for p in HERE.glob('*.py')},
         'physical_root':cohort['physical_root'],'scenes':ids,'seeds':SEEDS,'python':sys.executable,'torch':str(torch.__version__)}
    receipt=args.output/'design.json'
    if receipt.exists():
        if json.loads(receipt.read_bytes())!=json.loads(json.dumps(cfg)):raise ValueError('Conflicting experimental design in existing output')
    else:atomic(receipt,cfg)
    specs=[(sid,cohort['entries'][sid]['model'],seed) for seed in SEEDS for sid in ids]
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(cfg,)) as pool:
        for item in pool.map(run_cell,specs):
            if item is not None:print('finished',*item,flush=True)
    atomic(args.output/'finished.json',dict(scenes=len(ids),seeds=len(SEEDS),cells=len(specs)*48,elapsed_s=time.monotonic()-started))

if __name__=='__main__':main()

