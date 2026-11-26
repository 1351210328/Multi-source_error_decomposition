"""One study-wide frozen real comparison; idempotent registration, atomic per-task commits."""
from pathlib import Path
from contextlib import contextmanager
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
import uuid
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
EVAL=HERE.parent
ROOT=EVAL.parent
FORMAL=EVAL/'locked_final'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(EVAL/'v003'))
from inference.observability import certify, ordered_inputs
from inference.predict import FrozenScenePredictor, json_value as public_json_value
from audit.training_partitions import verify_completed
from matched_controls import SELECTION, bind
from env_check import environment
from real_data import BUDGETS,ROBOTS,SEEDS,describe,frozen_manifest,metrics,read_records,task_input,v1
import gtpn
import gtpn_ur5
from baselines import simple_predict

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def jsonable(value):
    if torch.is_tensor(value):return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [jsonable(v) for v in value]
    if isinstance(value,Path):return str(value)
    return value

def textfile(path,data):
    with path.open('w',encoding='utf-8') as f:
        json.dump(jsonable(data),f,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False);f.write('\n')
        f.flush();os.fsync(f.fileno())

def atom_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    textfile(tmp,data);os.replace(tmp,path)

@contextmanager
def exclusive(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('A live scorer already holds this study lock')
        yield

def model_path(run):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',run):raise ValueError('Invalid registered run identifier')
    path=ROOT/'runs'/run
    if not (path/'finished.json').is_file():raise RuntimeError('Training run has no verified finish marker')
    return path

def gtpn_path(r,n,ss,init):
    if ss==init:return EVAL/'v003'/'runs'/(f'gtpn_{n}_seed_{ss}' if r=='UR5' else f'gtpn_{r}_{n}_seed_{ss}')
    if n!=64:raise ValueError('5-member ensembles are registered at 64 records')
    return EVAL/'v006'/'runs'/f'{r}_n64_support{ss}_init{init}'

def fingerprint(run,robots,budgets,seeds,controls):
    p=model_path(run);manifest=EVAL/'v001'/'manifest.json';raw=json.loads(manifest.read_text())['hashes']
    for filename,sha in raw.items():
        if digest(v1.RAW/filename)!=sha:raise RuntimeError('Original metrology CSV has changed: '+filename)
    files={HERE/'locked_suite.py',ROOT/'inference'/'observability.py',ROOT/'inference'/'predict.py',manifest,EVAL/'v001'/'protocol.md',EVAL/'v006'/'protocol_addendum.md',EVAL/'v001'/'real_data.py',EVAL/'v005'/'robust_connection.py',p/'finished.json',p/'best.pt',p/'selected.json'}
    files.add(HERE/'matched_controls.py')
    if controls:
        if controls['selection_sha256']:
            files.add(SELECTION)
        for name in controls['names'].values():
            control=model_path(name)
            files.update(control/f for f in ('best.pt','config.json','finished.json','selected.json'))
            files.update((control/'code').glob('*.py'))
    files.update(p.glob('config.json'));files.update(p.glob('provenance.json'));files.update((p/'code').glob('*.py'))
    files.update(EVAL/'v003'/f for f in ('env_check.py','real_data.py','score_frozen.py','gtpn.py','gtpn_ur5.py','baselines.py'))
    files.update((EVAL/'v001'/'kuka_nominal').glob('*_macro.xacro'))
    for r in robots:
        for n in budgets:
            for s in seeds:
                for i in SEEDS if n==64 else [s]:
                    d=gtpn_path(r,n,s,i);files.update(d/f for f in ('config.json','weights.pt','finished.json'))
    return {str(f.relative_to(ROOT)):digest(f) for f in sorted(files)}

def audited_lineage(run):
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    audit_source=ROOT/'audit'/'training_partitions.py'
    spec=importlib.util.spec_from_file_location('locked_training_partitions',audit_source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    verify=getattr(module,'verify_completed',None)
    if not callable(verify):raise RuntimeError('Release audit verify_completed is unavailable')
    evidence=verify(model_path(run))
    if not isinstance(evidence,dict) or not evidence:raise RuntimeError('Release audit produced no proof')
    return {'auditor_sha256':digest(audit_source),'releaser_sha256':digest(ROOT/'audit'/'release_guard.py'),'proof':evidence}

def register(out,run,reason,formal,matched=False):
    robots=list(ROBOTS) if formal else ['UR5','R3330']
    seeds=list(SEEDS) if formal else [17,29]
    budgets=list(BUDGETS) if formal else [8,64]
    # This mandatory check precedes receipt creation, membership reuse and all test access.
    audit=audited_lineage(run) if formal or matched else None
    controls=bind(run,audit['proof'],verify_completed,formal) if formal or matched else None
    receipt=out/'receipt.json'
    if receipt.exists():
        x=json.loads(receipt.read_text())
        if (x['run'],x['split'],x['selection_reason'])!=(run,'test' if formal else 'development',reason):raise RuntimeError('An incompatible study is already registered; this directory admits one freeze')
        if x.get('training_lineage_audit')!=audit or x.get('matched_controls')!=controls:
            raise RuntimeError('Training lineage or matched comparisons changed')
        return x
    if not reason.strip():raise ValueError('Selection rationale must be nonempty')
    data={'run':run,'training_lineage_audit':audit,'matched_controls':controls,'split':'test' if formal else 'development','selection_reason':reason,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'robots':robots,'seeds':seeds,'budgets':budgets,'runtime':environment(),'fingerprints':fingerprint(run,robots,budgets,seeds,controls),'primary':'UR5/64, candidate vs same-support GTPN, upper paired bootstrap 95% ratio <= 1.10, and report point metric vs historical 0.2052967 mm; same-support five-init ensemble reported separately.'}
    atom_json(receipt,data);return data

def get_reference():
    spec=importlib.util.spec_from_file_location('locked_analytic_reference',EVAL/'v005'/'robust_connection.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.RobustConnectionPrior().eval()

def weight_predict(r,n,s,i,ids,q):
    folder=gtpn_path(r,n,s,i);cfg=json.loads((folder/'config.json').read_text())
    if cfg['support_ids']!=ids or cfg['seed']!=i:raise ValueError('GTPN support/initialization mismatch')
    state=torch.load(folder/'weights.pt',map_location='cpu',weights_only=True);net=gtpn.GTPN().eval();net.load_state_dict(state['state_dict'])
    tokens=gtpn_ur5.vector_input(q) if r=='UR5' else gtpn.vector_input(q,describe(r),np.array(cfg['flange_to_tcp_m']))
    with torch.no_grad():return net(*map(torch.from_numpy,tokens)).numpy()*np.array(state['target_scale'])+np.array(state['target_mu'])

def verify_job(folder,receipt_sha):
    record=json.loads((folder/'commit.json').read_text())
    if record['receipt_sha256']!=receipt_sha:raise ValueError('Task belongs to another freeze')
    for name,h in record['sha256'].items():
        if digest(folder/name)!=h:raise ValueError('Frozen task checksum mismatch: '+str(folder/name))
    return record

def make_job(out,folder,r,n,s,split,receipt_sha,network,controls,prior,records,manifest):
    d=Path(tempfile.mkdtemp(prefix=folder.name+'.',dir=out/'staging'))
    ids=manifest[r]['partitions'][split];sup=manifest[r]['support_order'][str(s)][:n];data=records[r]
    u=task_input(r,sup,ids,data);q,pc=(np.array([data[k][j] for k in ids]) for j in ('q','p'))
    with torch.no_grad():
        neural_inputs=ordered_inputs(u)
        raw=network(neural_inputs)
        z,_=certify(neural_inputs,raw,paired=hasattr(network,'paired_load'))
        total=z['total'].numpy();parts=z['parts'].numpy()
        phys=prior(u)['residual_mm'][n:].numpy()
        neural={label:model(neural_inputs)['total'][:,:3].numpy() for label,model in controls.items()}
    if not np.allclose(parts.sum(1),total,atol=5e-6):raise ValueError('Decomposition closure error')
    ps,qs,ys=(np.array([data[k][j] for k in sup]) for j in ('p','q','y'))
    predictions={**simple_predict(r,qs,ps,ys,q,pc),'candidate':total[:,:3],'strong_physical':phys,**neural}
    predictions['gtpn_single']=weight_predict(r,n,s,s,sup,q)
    if n==64:
        ensemble=[predictions['gtpn_single'] if init==s else weight_predict(r,n,s,init,sup,q) for init in SEEDS]
        predictions['gtpn_ensemble']=np.mean(ensemble,axis=0)
    # Query labels are collected only after every prediction has been produced.
    truth=np.array([data[k]['y'] for k in ids])
    if not all(np.isfinite(v).all() and v.shape==truth.shape for v in predictions.values()):raise ValueError('Invalid prediction')
    np.savez_compressed(d/'results.npz',ids=np.array(ids),truth=truth,support=np.array(sup),total=total,parts=parts,**predictions)
    textfile(d/'completion.json',public_json_value(z['completion']))
    textfile(d/'commit.json',{'receipt_sha256':receipt_sha,'robot':r,'budget':n,'seed':s,'sha256':{f:digest(d/f) for f in ('results.npz','completion.json')}})
    os.replace(d,folder)
    return verify_job(folder,receipt_sha)

def bootstrap(candidate,comparison,grp):
    n=len(grp);groups,idx=np.unique(grp,return_inverse=True);g=len(groups);counts=np.bincount(idx)
    rng=np.random.default_rng(79191)
    ss=rng.integers(len(candidate),size=(10000,len(candidate)));freq=rng.multinomial(g,np.ones(g)/g,size=10000)
    def stats(raw):
        agg=np.stack([np.bincount(idx,abs(x).mean(1)) for x in raw])
        return np.einsum('bg,bg->b',agg[ss].mean(1),freq)/(freq@counts)
    ca,co=stats(candidate),stats(comparison);v=ca/co
    pointA=float(np.mean(abs(candidate)));pointB=float(np.mean(abs(comparison)))
    return {'candidate_macro_mae_mm':pointA,'comparator_macro_mae_mm':pointB,'ratio':pointA/pointB,'ratio_upper95':np.quantile(v,.95),'ratio_interval_95':np.quantile(v,[.025,.975]),'difference_interval_95_mm':np.quantile(ca-co,[.025,.975]),'candidate_mae_interval_95_mm':np.quantile(ca,[.025,.975]),'n_query_records':n,'n_groups':g,'n_support_draws':len(candidate)}

def summarize(out,x,rs,man):
    primary={};rows=[]
    history=dict(UR5=np.mean([.1911,.1953,.1735]),R2700=np.mean([.378,.4878,.3279]),R3100=np.mean([.1483,.1104,.1101]),R3330=np.mean([.1412,.1999,.1125]))
    for r in x['robots']:
        for n in x['budgets']:
            batches={};ids=man[r]['partitions'][x['split']]
            for s in x['seeds']:
                d=out/'jobs'/f'{r}_n{n}_s{s}';verify_job(d,rs)
                with np.load(d/'results.npz') as a:
                    if list(a['ids'])!=ids:raise RuntimeError('Query identifier mismatch')
                    for key in set(a.files)-{'ids','truth','total','parts','support'}:
                        delta=a[key]-a['truth'];batches.setdefault(key,[]).append(delta)
                        rows.append({'robot':r,'budget':n,'seed':s,'method':key,'metrics':metrics(a['truth'],a[key])})
            if n==64:
                ref={k:bootstrap(np.array(batches['candidate']),np.array(batches[k]),[man[r]['group_id'][i] for i in ids]) for k in ('gtpn_single','gtpn_ensemble','strong_physical',*((x.get('matched_controls') or {}).get('names',{})))}
                ref['historical_marker_mm']=1.1*float(history[r]);ref['observed_within_historical_marker']=ref['gtpn_single']['candidate_macro_mae_mm']<=ref['historical_marker_mm']
                ref['paired_single_working_margin_pass']=ref['gtpn_single']['ratio_upper95']<=1.10
                primary[r]=ref
    atom_json(out/'seed_metrics.json',rows);atom_json(out/'paired64.json',primary)
    atom_json(out/'finished.json',{'split':x['split'],'run':x['run'],'receipt_sha256':rs,'jobs':len(list((out/'jobs').iterdir())),'result_sha256':{k:digest(out/k) for k in ('seed_metrics.json','paired64.json')},'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})

def run_once(out,formal,max_new):
    if not (out/'receipt.json').exists():raise RuntimeError('Register the selected candidate before scoring')
    x=json.loads((out/'receipt.json').read_text());rs=digest(out/'receipt.json');split='test' if formal else 'development'
    if x['split']!=split:raise RuntimeError('Receipt split mismatch')
    controls=x.get('matched_controls')
    if formal or controls:
        audit=audited_lineage(x['run'])
        if x.get('training_lineage_audit')!=audit or controls!=bind(x['run'],audit['proof'],verify_completed,formal):
            raise RuntimeError('Missing or changed training lineage, comparator or selection proof')
    if x['runtime']!=environment() or x['fingerprints']!=fingerprint(x['run'],x['robots'],x['budgets'],x['seeds'],controls):raise RuntimeError('Frozen environment/source mismatch')
    if (out/'finished.json').exists():
        z=json.loads((out/'finished.json').read_text())
        if z['receipt_sha256']!=rs or any(digest(out/k)!=h for k,h in z['result_sha256'].items()):raise ValueError('Final artifact checksum mismatch')
        for d in (out/'jobs').iterdir():verify_job(d,rs)
        print('Previously completed immutable suite verified; no predictions repeated',flush=True);return
    (out/'jobs').mkdir(exist_ok=True);(out/'staging').mkdir(exist_ok=True)
    torch.set_num_threads(2)
    net=FrozenScenePredictor(model_path(x['run'])/'best.pt').model
    neural={k:FrozenScenePredictor(model_path(name)/'best.pt').model for k,name in (controls or {}).get('names',{}).items()}
    prior=get_reference();raw=read_records();m=frozen_manifest();new=0
    for robot in x['robots']:
        for n in x['budgets']:
            for s in x['seeds']:
                d=out/'jobs'/f'{robot}_n{n}_s{s}'
                if d.exists():verify_job(d,rs);continue
                make_job(out,d,robot,n,s,split,rs,net,neural,prior,raw,m);new+=1
                print('Committed',d.name,flush=True)
                if max_new is not None and new>=max_new:return
    summarize(out,x,rs,m);print('Completed and sealed',out,flush=True)

def main():
    cli=argparse.ArgumentParser();sub=cli.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('register');a.add_argument('--run',required=True);a.add_argument('--reason',required=True)
    b=sub.add_parser('run')
    c=sub.add_parser('rehearse');c.add_argument('--run',required=True);c.add_argument('--directory',required=True,type=Path);c.add_argument('--max-new-jobs',type=int);c.add_argument('--matched-controls',action='store_true')
    opts=cli.parse_args();formal=opts.mode!='rehearse';out=FORMAL if formal else opts.directory.resolve()
    if not formal and (out==FORMAL or FORMAL in out.parents):raise ValueError('Rehearsal cannot use the official test location')
    with exclusive(out):
        if opts.mode=='register':
            register(out,opts.run,opts.reason,True);print('Registered selected candidate without scoring',out,flush=True)
        elif opts.mode=='run':run_once(out,True,None)
        else:
            register(out,opts.run,'development-only restart verification',False,opts.matched_controls);run_once(out,False,opts.max_new_jobs)
if __name__=='__main__':main()
