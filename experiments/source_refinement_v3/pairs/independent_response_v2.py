"""Independent stage-3 native response study, opened only after population and weight sealing."""
import argparse, csv, fcntl, hashlib, itertools, math, multiprocessing as mp, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from dataset import HERE,STAGE,ROOT,read,digest,blind_gate,list_pairs,load_pair
from audit_data import atomic
sys.path.insert(0,str(ROOT))
from inference.predict import load_model_class
import torch
SOURCES=['installation','joint','payload','unknown']
PARENT=ROOT/'experiments/full_coverage_v2/runs/coverage_rebase_std17'
ART=HERE/'response_study_v2'
DESIGN=ART/'registered.json'
HIST='e62258bbccfd189517e6b95e061680de7f796e6a9996f7050db38421b58d2655'
CONFIG={
    'primary_mechanisms':['flex'],'pooled_secondary_mechanisms':['flex','com','coupled'],'primary_sources':['payload','unknown'],
    'seeds':{'development':397,'blind':719},'frames':['scene','actual_base'],'profiles':['full','mixed','position_only'],
    'budgets':[[16,16],[64,32]],'query_count':24,'near_zero_mm':.01,'near_zero_deg':.001,'bootstrap':4000,'bootstrap_seed':891233,
    'parent_sha256':HIST,'aggregation':'within task root mean squared Euclidean response vector error, averaged over tasks, then over mechanism per parent, then parent per model, then equal models. Bootstrap paired parent cluster with hierarchical model resampling. Separate balanced complete-case sensitivity also reported.',
    'directions':'source response angle between nonzero predicted and reference vectors with truth amplitude > registered cutoff; report direction coverage and missed observable responses',
    'source_order':SOURCES,'blind_uses_previously_unseen_strengths_and_fresh_native_parents':True
}
def resolve(x):
    p=Path(x)
    return next(r/p for r in (ROOT,STAGE) if (r/p).exists())
def model(path,src):
    d=torch.load(path,weights_only=True,map_location='cpu')
    net=load_model_class(src)(**d.get('model_kwargs',{})).eval()
    net.load_state_dict(d['state_dict'])
    return net
ACTIVE={}
def init(spec):
    torch.set_num_threads(1)
    if digest(PARENT/'epoch_2.pt')!=HIST:raise ValueError('Changed 4300 parent checkpoint')
    if spec['role']=='blind':assert blind_gate()==spec['selection_sha256']
    ACTIVE.update(spec=spec,nets=[model(PARENT/'epoch_2.pt',PARENT/'code'),model(resolve(spec['checkpoint']),resolve(spec['code_dir']))])
def truth(t):
    ys=t['targets']['query'];a=np.asarray([[r['contributions'][k]['position_mean_mm']+r['contributions'][k]['orientation_rotvec_deg'] for k in SOURCES] for r in ys],dtype=float)
    tot=np.asarray([r['total_position_mean_mm']+r['total_orientation_rotvec_deg'] for r in ys],float)
    return a,tot
def arr(z,k):return z[k].detach().double().numpy()
def rel_geodesic(x):
    a,b=x
    return Rotation.from_rotvec(b,degrees=True)*Rotation.from_rotvec(a,degrees=True).inv()
def norm(a):return np.linalg.norm(a,axis=-1)
def rms(a):return float(np.sqrt(np.mean(np.square(a))))
def angle(lhs,rhs):return np.degrees(np.arccos(np.clip((lhs*rhs).sum(1)/(norm(lhs)*norm(rhs)),-1,1)))
def metrics(a,b,y,z):
    src0,tot0=y;src1,tot1=z
    parts=(arr(a,'parts'),arr(b,'parts'));totals=(arr(a,'total'),arr(b,'total'));result=[]
    closures=[float(np.abs(p.sum(1)-v).max()) for p,v in zip(parts,totals)]
    if max(closures)>5e-5 or not all(np.isfinite(x).all() for x in (*parts,*totals)):raise ValueError('Invalid deployed outputs')
    for name,k in zip(SOURCES,range(4)):
        vals={}
        for tag,slice_,cut in [('mm',slice(0,3),CONFIG['near_zero_mm']),('deg',slice(3,6),CONFIG['near_zero_deg'])]:
            actual=src1[:,k,slice_]-src0[:,k,slice_];pred=parts[1][:,k,slice_]-parts[0][:,k,slice_]
            lens=norm(actual);plens=norm(pred);near=lens<=cut;observed=~near
            direct=observed & (plens>1e-9)
            vals[tag]={'response_rmse':rms(norm(pred-actual)),'true_rms':rms(lens),'predicted_rms':rms(plens),
                       'point_rmse':rms(np.concatenate([norm(parts[i][:,k,slice_]-[src0,src1][i][:,k,slice_]) for i in (0,1)])),
                       'near_zero_n':int(near.sum()),'near_zero_pred_squared':float(np.square(plens[near]).sum()),
                       'observable_n':int(observed.sum()),'direction_n':int(direct.sum()),
                       'direction_deg_sum':float(angle(actual[direct],pred[direct]).sum()) if direct.any() else 0.,
                       'mean_axial_delta':(pred-actual).mean(0).tolist()}
        result.append(vals)
    obs_angle=rel_geodesic([tot0[:,3:],tot1[:,3:]])
    pred_angle=rel_geodesic([totals[0][:,3:],totals[1][:,3:]])
    return {'sources':result,'total_response_mm':rms(norm(totals[1][:,:3]-totals[0][:,:3]-(tot1[:,:3]-tot0[:,:3]))),
            'total_response_geodesic_deg':rms(np.rad2deg((pred_angle*obs_angle.inv()).magnitude())),'max_closure':max(closures)}
def work(obj):
    d=ACTIVE['spec'];out=Path(d['out']);ident=obj['variant']
    file=out/'variants'/(ident+'.json')
    if file.exists():
        j=read(file);assert j['registration_sha256']==d['registered_job_sha256'] and len(j['episodes'])==12;return
    tasks=[]
    with torch.inference_mode():
        for fr,pr,(n,p) in itertools.product(CONFIG['frames'],CONFIG['profiles'],CONFIG['budgets']):
            x=load_pair(obj['parent'],ident,frame=fr,profile=pr,n_support=n,support_poses=p,n_query=24,seed=CONFIG['seeds'][d['role']])
            aa,bb=x['a'],x['b'];a,b=truth(aa),truth(bb)
            z=[(net(aa['inputs']),net(bb['inputs'])) for net in ACTIVE['nets']]
            diff=max(float(np.abs(arr(za,'total')-arr(zb,'total')).max()) for za,zb in zip(z[0],z[1]))
            tasks.append(dict(episode_id=x['episode_id'],frame=fr,profile=pr,budget=n,query_count=len(a[0]),parent_total_difference=diff,
                parent=metrics(*z[0],a,b),selected=metrics(*z[1],a,b)))
    atomic(file,dict(pair=obj,episodes=tasks,registration_sha256=d['registered_job_sha256']))
def summarize(spec,objs):
    out=Path(spec['out']);recs=[read(out/'variants'/(o['variant']+'.json')) for o in objs]
    labels=['parent','selected'];groups=defaultdict(list)
    by_condition=defaultdict(list)
    total_equal=0
    for r in recs:
        o=r['pair']
        for t in r['episodes']:
            total_equal=max(total_equal,t['parent_total_difference'])
            for j,s in enumerate(SOURCES):
                for u in ('mm','deg'):
                    row=[t[k]['sources'][j][u]['response_rmse'] for k in labels]
                    row+= [t['parent']['sources'][j][u]['true_rms']]
                    groups[(s,u,o['parent'],o['model'],o['mechanism'])].append(row)
                    by_condition[(s,u,o['mechanism'],t['frame'],t['profile'],t['budget'],o['model'],o['parent'])].append([t[k]['sources'][j][u] for k in labels])
    primary=CONFIG['primary_mechanisms']
    def block(s,unit,mechanisms,complete):
        perparent=defaultdict(dict)
        for (source,u,p,m,mech),v in groups.items():
            if s==source and unit==u and mech in mechanisms:perparent[m,p][mech]=np.mean(v,0)
        bymodel=defaultdict(list)
        for (m,p),v in sorted(perparent.items()):
            if not complete or set(mechanisms)==set(v):bymodel[m].append(np.mean(list(v.values()),axis=0))
        if not bymodel:return None
        estimates=np.array([np.mean(v,axis=0) for v in bymodel.values()])
        rng=np.random.default_rng(CONFIG['bootstrap_seed']);n=CONFIG['bootstrap'];t=[]
        # Preserve parent-level pairing even for incomplete physical mechanisms.
        for a in bymodel.values():
            v=np.array(a)
            use=rng.integers(0,len(a),size=(n,len(a)))
            t.append((v[:,1]-v[:,0])[use].mean(1))
        per=np.stack(t,1);draw=rng.integers(0,len(t),size=(n,len(t)));weights=np.broadcast_to(np.arange(n)[:,None],draw.shape)
        mid=estimates.mean(0);ci=np.quantile(per[weights,draw].mean(1),[.025,.975])
        return dict(parent=float(mid[0]),selected=float(mid[1]),truth=float(mid[2]),selected_minus_parent=float(mid[1]-mid[0]),
                    paired95=ci.tolist(),models=len(bymodel),parents=sum(map(len,bymodel.values())))
    rows={m:{s:{u:block(s,u,[m],True) for u in ('mm','deg')} for s in SOURCES} for m in sorted({r['pair']['mechanism'] for r in recs})}
    main={s:block(s,'mm',primary,False) for s in ('payload','unknown')}
    cc={s:block(s,'mm',primary,True) for s in ('payload','unknown')}
    pooled={s:block(s,'mm',CONFIG['pooled_secondary_mechanisms'],False) for s in ('payload','unknown')}
    pooled_complete={s:block(s,'mm',CONFIG['pooled_secondary_mechanisms'],True) for s in ('payload','unknown')}
    near=0;alln=0
    for rr in recs:
        if rr['pair']['mechanism'] in primary:
            for e in rr['episodes']:
                near+=e['parent']['sources'][3]['mm']['near_zero_n'];alln+=e['query_count']
    if alln and near!=alln:raise ValueError('Flex-only fixed-unknown premise differs; preserve row-level thresholds without post-hoc substitution.')
    table=out/'response_by_condition.csv'
    with table.open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['source','unit','mechanism','frame','profile','support','model','parent','method','mean_response_rmse','mean_point_rmse','true_signal_rms','near_zero_queries','false_response_rms','observable_queries','direction_count','direction_deg','reference_direction_coverage'])
        for key,items in sorted(by_condition.items()):
            for ix,method in enumerate(labels):
                v=[a[ix] for a in items];get=lambda field:sum(z[field] for z in v)
                nz=get('near_zero_n');nn=get('direction_n');q=get('observable_n')
                w.writerow([*key,method,np.mean([a['response_rmse'] for a in v]),np.mean([a['point_rmse'] for a in v]),np.mean([a['true_rms'] for a in v]),nz,(get('near_zero_pred_squared')/nz)**.5 if nz else '',q,nn,get('direction_deg_sum')/nn if nn else '',nn/q if q else ''])
    atomic(out/'finished.json',dict(scope=spec['role'],selected_weight_sha256=spec['weights_sha256'],baseline_sha256=HIST,
            mechanisms=rows,primary=main,complete_parent_primary=cc,pooled_secondary=pooled,complete_parent_pooled_secondary=pooled_complete,primary_unknown_near_zero_queries=near,primary_unknown_total_queries=alln,variants=len(recs),parents=len({r['pair']['parent'] for r in recs}),models=len({r['pair']['model'] for r in recs}),episodes=12*len(recs),query_evaluations=24*12*len(recs),max_total_difference=total_equal,
            per_condition_sha256=digest(table),registration_sha256=spec['registered_job_sha256'],variant_results_sha256={r['pair']['variant']:digest(out/'variants'/(r['pair']['variant']+'.json')) for r in recs}))
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('rehearsal','blind'),required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--wait',action='store_true');args=p.parse_args()
    if read(DESIGN)!=CONFIG:raise ValueError('Response study plan changed')
    role='development' if args.mode=='rehearsal' else 'blind';out=ART/args.mode
    out.mkdir(exist_ok=True);(out/'variants').mkdir(exist_ok=True)
    with (out/'job.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if role=='blind':
            dec=STAGE/'selection/locked.json';seal=HERE/'population_blind.json'
            if args.wait:
                while not seal.exists() or not dec.exists():time.sleep(12)
            selection_hash=blind_gate();d=read(dec)
            accepted=set(read(seal)['accepted_ids']);objs=[o for o in list_pairs(role) if o['variant'] in accepted]
            assert len(objs)==len(accepted) and objs
            p,sr=resolve(d['checkpoint']),resolve(d['code_dir'])
        else:
            selection_hash=None;seal=None
            objs=list_pairs(role,True)[:2];p=PARENT/'epoch_2.pt';sr=PARENT/'code';assert objs
        regs={'selection_sha256':selection_hash,'weights_sha256':digest(p),'checkpoint':str(p),'code_dir':str(sr),'out':str(out),
           'role':role,'design_sha256':digest(DESIGN),'data_design_sha256':digest(HERE/'design.json'),'source_sha256':digest(Path(__file__)),
           'population_sha256':digest(seal) if seal else None,'variant_ids':[o['variant'] for o in objs]}
        jf=out/'registered_job.json'
        if jf.exists() and read(jf)!=regs:raise ValueError('Incompatible existing job')
        if not jf.exists():atomic(jf,regs)
        regs['registered_job_sha256']=digest(jf)
        with mp.get_context('fork').Pool(args.workers,initializer=init,initargs=(regs,)) as pool:
            list(pool.imap_unordered(work,objs))
        summarize(regs,objs)
if __name__=='__main__':main()

