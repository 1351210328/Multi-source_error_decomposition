"""Score both Deep Sets comparators on the previously frozen candidate-selection panel."""
import argparse,hashlib,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SELECT=ROOT/'experiments/audited_selection_v1'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments/v001'));sys.path.insert(0,str(ROOT/'production'))
from audit.training_partitions import verify_completed
from virtual_metrics import score,score_total
from losses import objective,total_objective
from fast_scene import load_scene

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def metrics(record):
    m=record['metrics']
    result={k:m[k] for k in ('position_vector_rmse_mm','orientation_geodesic_rmse_deg','cancelling_position_error_mm') if k in m}
    if 'joint_objective' in record:result['joint_objective']=record['joint_objective']
    for source,val in m.get('sources',{}).items():
        result[source+'_position_rmse_mm']=val['error_position_rmse_mm']
        result[source+'_rotvec_rmse_deg']=val['error_rotvec_rmse_deg']
    return result

def macro(results):
    return {k:float(np.mean([np.mean([x[k] for x in vals]) for vals in results.values()])) for k in next(iter(results.values()))[0]}

def evaluate(name):
    torch.set_num_threads(1)
    dp=SELECT/'design.json';d=json.loads(dp.read_bytes())
    source=Path(d['cohort']);co=json.loads(source.read_bytes())
    if digest(source)!=d['cohort_sha256'] or digest(SELECT/'panel.py')!=d['source']:raise ValueError('Registered panel changed')
    rp=ROOT/'runs'/name;proof=verify_completed(rp)
    ds=json.loads((rp/'physical_splits.json').read_bytes())['entries']
    parents={v['parent_fixed_scene_id'] for v in ds.values() if v['split']=='train'}
    if any(ds[s]['split']!='development' or co['entries'][s]['parent_fixed_scene_id'] in parents for s in d['ids']):raise ValueError('Cross-scale partition leakage')
    sys.path.insert(0,str(rp/'code'))
    from model import SceneModel
    ck=torch.load(rp/'best.pt',map_location='cpu',weights_only=True);net=SceneModel(**ck['model_kwargs']).eval();net.load_state_dict(ck['state_dict'])
    out=HERE/'results'/name/'panel';out.mkdir(exist_ok=True)
    summary=defaultdict(list);episodes=0;all_rows={}
    for sid in d['ids']:
        path=out/(sid+'.json')
        if not path.exists():
            rows=[]
            with torch.inference_mode():
                for frame in d['frames']:
                    sc=load_scene(sid,frame,root=Path(co['physical_root']))
                    for profile,n,poses in d['designs']:
                        for seed in d['seeds']:
                            task=sc.sample_task(n_support=n,n_query=d['queries'],seed=seed,episode=0,profile=profile,missing_rate=.5,support_poses=poses)
                            pred=net(task['inputs'])
                            if net.total_only:
                                if 'parts' in pred:raise ValueError('Direct-total model exposed spurious source components')
                                met=score_total(task,pred)
                            else:
                                met=score(task,pred,strict=True)
                            ix={k:[r['source_row_0based'] for r in v] for k,v in task['metadata']['records'].items()}
                            row={'frame':frame,'profile':profile,'records':n,'poses':poses,'seed':seed,
                                 'indices_sha256':hashlib.sha256(json.dumps(ix,sort_keys=True).encode()).hexdigest(),'metrics':met}
                            if not net.total_only:row['joint_objective']=float(objective(task,pred,2.,.1))
                            rows.append(row)
            tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False)+'\n');tmp.replace(path)
        rows=json.loads(path.read_bytes());all_rows[sid]=rows
        if len(rows)!=len(d['frames'])*len(d['designs'])*len(d['seeds']):raise ValueError('Incomplete episode count')
        episodes+=len(rows);points=[metrics(r) for r in rows]
        summary[co['entries'][sid]['model']].append({k:float(np.mean([p[k] for p in points])) for k in points[0]})
    data={'run':name,'released_test':False,'audit':proof,'design_sha256':digest(dp),'cases':episodes,'scenes':len(d['ids']),
          'total_only':net.total_only,'torch':str(torch.__version__),'python':sys.executable,'model_macro':macro(summary)}
    (out/'finished.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);evaluate(p.parse_args().run)

