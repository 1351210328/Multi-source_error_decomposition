"""Paired strict development, all masks and poses held fixed across two coordinate views."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib,json,os,sys
import argparse
import numpy as np
import torch
from model import SceneModel
from physical_model import SceneModel as Physical
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'runs/strict1_v008_pose_kernel_s41/code'
sys.path.append(str(SOURCE))
from fast_scene import load_scene
from cohort import stratified
from virtual_metrics import score
MODES=('old','disable_mix','metrology','isotropic','risk')
STATE={}

def init(checkpoint,root,out,geometric_std):
    torch.set_num_threads(1)
    ck=torch.load(checkpoint,weights_only=True,map_location='cpu')
    net=SceneModel(**ck.get('model_kwargs',{})).eval()
    net.load_state_dict(ck.get('state_dict',ck))
    STATE.update(net=net,root=root,out=out,geometric_std=geometric_std)

@torch.no_grad()
def work(item):
    sid,seed=item
    rows=[];net=STATE['net']
    for frame in ('scene','actual_base'):
        ds=load_scene(sid,frame=frame,root=STATE['root'])
        for n,poses in ((16,16),(64,32)):
            for profile in ('full','orientation_hidden'):
                t=ds.sample_task(n_support=n,n_query=12,seed=seed,episode=0,profile=profile,missing_rate=.5,support_poses=poses)
                if STATE['geometric_std']:
                    from mechanism_extension import with_geometric_remainder
                    t=with_geometric_remainder(t,process_seed=187421,std_mm=STATE['geometric_std'])
                ids={k:[x['sample_id'] for x in t['metadata']['records'][k]] for k in ('support','query')}
                signature=hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest()
                for mode in MODES:
                    net.residual_mode=mode
                    # For these profiles all query physical inputs are present, so the
                    # outer total expert gets exactly zero weight. Check the equivalence
                    # once per scene/seed against the complete inference entry point.
                    pred=Physical.forward(net,t['inputs'],True)
                    if n==16 and profile=='full' and mode=='risk':
                        assert torch.allclose(pred['parts'],net(t['inputs'])['parts'],rtol=1e-6,atol=1e-6)
                    m=score(t,pred,False)
                    rows.append(dict(sid=sid,seed=seed,frame=frame,n=n,poses=poses,profile=profile,mode=mode,
                        records_sha256=signature,total=m['position_vector_rmse_mm'],parts={s:v['error_position_rmse_mm'] for s,v in m['sources'].items()},
                        angle=m['orientation_geodesic_rmse_deg'],diagnostics={k:v for k,v in pred['diagnostics'].items() if 'risk_mm' in k or k=='metrology_weight'}))
    (STATE['out']/f'{sid}.s{seed}.json').write_text(json.dumps(rows,allow_nan=False)+'\n')
    return sid,seed

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path,default=ROOT/'runs/strict1_v008_pose_kernel_s41/best.pt')
    ap.add_argument('--out',type=Path,default=HERE/'paired_development')
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--geometric-std',type=float,default=0.,help='Independent analytic geometric remainder scale; zero uses native labels')
    args=ap.parse_args();args.out.mkdir(exist_ok=False)
    manifest=ROOT/'manifests/strict_stage1.json';co=json.loads(manifest.read_bytes())
    ids=stratified(co['entries'],'development',8,20261118)
    items=[(sid,s) for s in (17,29,41,53,67) for sid in ids]
    (args.out/'design.json').write_text(json.dumps(dict(scenes=ids,checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),seeds=[17,29,41,53,67],geometric_remainder_std=args.geometric_std,python=sys.executable),indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(args.checkpoint,Path(co['physical_root']),args.out,args.geometric_std)) as pool:
        for item in pool.map(work,items):print('finished',*item,flush=True)
    data=[r for p in args.out.glob('phys*.json') for r in json.loads(p.read_bytes())]
    assert len(data)==1600
    sides={}
    for r in data:
        key=r['sid'],r['seed'],r['n'],r['profile']
        if key in sides and sides[key]!=r['records_sha256']:raise ValueError('Unpaired coordinate comparisons')
        sides[key]=r['records_sha256']
    summary=[]
    for frame in ('scene','actual_base'):
      for n in (16,64):
       for prof in ('full','orientation_hidden'):
        for mode in MODES:
            sub=[r for r in data if (r['frame'],r['n'],r['profile'],r['mode'])==(frame,n,prof,mode)]
            weights=[r['diagnostics']['metrology_weight'] for r in sub if 'metrology_weight' in r['diagnostics']]
            summary.append(dict(frame=frame,n=n,profile=prof,mode=mode,unknown=float(np.mean([r['parts']['unknown'] for r in sub])),
                total=float(np.mean([r['total'] for r in sub])),metrology=float(np.mean(weights)) if weights else None))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()

