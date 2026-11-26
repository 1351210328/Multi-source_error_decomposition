"""Evaluate a registered, frozen model using only public task inputs. Prevent test reuse."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import torch
from real_data import BASE, SEEDS, BUDGETS, ROBOTS, frozen_manifest, metrics, read_records, task_input

def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def load_model(model_dir, checkpoint):
    sys.path.insert(0,str(Path(model_dir).resolve()))
    import model
    cls=getattr(model,'SceneModel',None) or getattr(model,'DecompositionModel',None)
    if not cls:
        classes=[v for v in vars(model).values() if isinstance(v,type) and issubclass(v,torch.nn.Module) and v.__module__=='model']
        if len(classes)!=1:raise RuntimeError('Specify model class for this implementation')
        cls=classes[0]
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
    config=ckpt.get('model_kwargs',{})
    net=cls(**config)
    for field in ('state_dict','model_state_dict','model','weights'):
        if field in ckpt and isinstance(ckpt[field],dict):
            state=ckpt[field];break
    else:state=ckpt
    net.load_state_dict(state,strict=True)
    return net.eval()

def evaluate(model_dir, checkpoint, split, output, robot_names, budgets, freeze):
    if output.exists():raise FileExistsError(output)
    fingerprint=digest(checkpoint)
    if split!='development':
        if freeze is None: raise ValueError('Locked split requires predeclared freeze receipt')
        receipt=json.loads(Path(freeze).read_text())
        if receipt['checkpoint_sha256']!=fingerprint or receipt['split_sha256']!=digest(BASE/'manifest.json') or receipt['model_sha256']!=digest(Path(model_dir)/'model.py'):
            raise ValueError('Freeze fingerprint mismatch')
    net=load_model(model_dir,checkpoint);raw=read_records();manifest=frozen_manifest()
    output.mkdir(parents=True)
    cfg={'checkpoint':str(Path(checkpoint).resolve()),'checkpoint_sha256':fingerprint,'model_sha256':digest(Path(model_dir)/'model.py'),'manifest_sha256':digest(BASE/'manifest.json'),'task_adapter_sha256':digest(BASE/'real_data.py'),'score_code_sha256':digest(__file__),'shared_v001_adapter_sha256':digest(BASE.parent/'v001'/'real_data.py'),'geometry_sha256':digest(Path(model_dir)/'geometry.py'),'torch':torch.__version__,'split':split,'robots':robot_names,'budgets':budgets,'seeds':list(SEEDS),'device':'cpu','locked_freeze':str(freeze)}
    (output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    torch.set_num_threads(2)
    entries=[]
    for code in robot_names:
        ids=manifest[code]['partitions'][split]
        y=np.stack([raw[code][i]['y'] for i in ids])
        for n in budgets:
            for seed in SEEDS:
                started=time.monotonic()
                support=manifest[code]['support_order'][str(seed)][:n]
                if len(support)<n:raise ValueError('Support budget exceeds available records')
                inputs=task_input(code,support,ids,raw[code])
                with torch.no_grad():res=net(inputs)
                total=res['total'].cpu().numpy();parts=res['parts'].cpu().numpy()
                if not np.isfinite(total).all() or not np.allclose(parts.sum(1),total,atol=5e-6):raise ValueError('Invalid output')
                status_counts={}
                def collect(node):
                    if isinstance(node,dict):
                        for k,v in node.items():
                            if k=='status':
                                for name in v if isinstance(v,list) else [v]:
                                    status_counts[name]=status_counts.get(name,0)+1
                            else:collect(v)
                collect(res['completion'])
                np.savez_compressed(output/f'{code}_n{n}_s{seed}.npz',ids=np.array(ids),truth=y,pred=total[:,:3],total=total,parts=parts)
                entry={'robot':code,'budget':n,'seed':seed,'n_queries':len(ids),'evidence':'full_nominal_interface' if code=='UR5' else 'nominal_chain_and_flange_axes_derived_position_only_scores','metrics':metrics(y,total[:,:3]),'elapsed_s':time.monotonic()-started,'completion_status_counts':status_counts}
                entries.append(entry)
                with (output/'metrics.jsonl').open('a') as stream: print(json.dumps(entry),file=stream)
    summary={}
    for code in robot_names:
        summary[code]={}
        for n in budgets:
            vals=[x['metrics'] for x in entries if x['robot']==code and x['budget']==n]
            summary[code][str(n)]={k:np.mean([v[k] for v in vals],axis=0).tolist() for k in vals[0]}
    (output/'summary.json').write_text(json.dumps(summary,indent=1)+'\n')
    print(json.dumps({code:summary[code][str(max(budgets))]['macro_mae'] for code in robot_names}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=['development','test'],default='development');p.add_argument('--freeze',type=Path);p.add_argument('--robots',nargs='+',choices=ROBOTS,default=list(ROBOTS));p.add_argument('--budgets',nargs='+',type=int,default=list(BUDGETS))
    a=p.parse_args();evaluate(a.model_dir,a.checkpoint,a.split,a.output,a.robots,a.budgets,a.freeze)
