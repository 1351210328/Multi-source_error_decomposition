"""Row-weighted paired calibration estimates and installation-cluster resampling."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from score import HERE,BUDGETS,dh,put
NAMES=('v5_constrained_no_install_shift','v6_load_gate')
SRC=('installation','joint','payload','unknown')
AX=('X_mm','Y_mm','Z_mm','rotX_deg','rotY_deg','rotZ_deg')

def fmt(v,squared=False):
    # Inputs are mean counts or mean paired count changes divided by rows; SSE entries retain physical units squared.
    o=dict(source_axis=v[...,:24].reshape(v.shape[:-1]+(4,6)),source_axis_avg_domain=v[...,:24].reshape(v.shape[:-1]+(4,2,3)).mean(-1),
        source_all3=v[...,24:32].reshape(v.shape[:-1]+(4,2)),joint_axis=v[...,32:38],
        domain_joint=v[...,32:38].reshape(v.shape[:-1]+(2,3)).mean(-1),joint_all_3d=v[...,38:40],joint_all_six=v[...,40])
    if squared:o['vector_rmse']=np.sqrt(np.maximum(0,v[...,41:65].reshape(v.shape[:-1]+(4,2,3)).sum(-1)))
    return {k:val.tolist() for k,val in o.items()}

def aggregate(values,counts,boots):
    m=values.sum(0);n=counts.sum(0)
    if n==0:return {'rows':0}
    p=m/n
    d=values[:,1]-values[:,0];den=boots@counts
    if np.any(den==0):raise RuntimeError('Empty installation bootstrap subgroup')
    raw=(boots@d)/den[:,None]
    # nonlinear RMSE differences are calculated separately for both models within each paired cluster draw.
    ss=[(boots@values[:,j,41:65])/den[:,None] for j in (0,1)]
    rm=[np.sqrt(np.maximum(0,x.reshape(-1,4,2,3).sum(-1))) for x in ss]
    bootmetrics=fmt(raw)
    cis={k:np.quantile(np.asarray(v),[.025,.975],axis=0).tolist() for k,v in bootmetrics.items()}
    cis['vector_rmse']=np.quantile(rm[1]-rm[0],[.025,.975],axis=0).tolist()
    delta=fmt(p[1]-p[0]);arms={key:fmt(p[j],squared=True) for j,key in enumerate(NAMES)}
    delta['vector_rmse']=(np.array(arms[NAMES[1]]['vector_rmse'])-arms[NAMES[0]]['vector_rmse']).tolist()
    return dict(rows=int(n),installations=int((counts>0).sum()),arms=arms,candidate_minus_parent=delta,
                paired_installation_cluster_percentile_95ci=cis,success_numerators_per_arm={x:{'four_source_each_axis':m[j,32:38].astype('i8').tolist(),'all12_each_domain':m[j,38:40].astype('i8').tolist()} for j,x in enumerate(NAMES)})

def main():
    reg=json.loads((HERE/'protocol.json').read_bytes())
    scenes=[];counts=[];tot=[];folds=[];calls=[];profiles=[];models=[];hashes={};max_gap=0.
    for sid,pr,lay,_ in reg['specs']:
        p=HERE/'scenes'/(sid+'.npz');hashes[p.name]=dh(p)
        with np.load(p,allow_pickle=False) as z:
            scenes.append(z['metric']);counts.append(z['counts']);folds.append(z['fold_eligibility']);tot.append(z['total_squares']);calls.append(z['calls'])
            profiles.append(str(z['profile']));models.append(str(z['robot']));max_gap=max(max_gap,z['closure'].item())
            if str(z['profile'])!=pr or str(z['layout'])!=lay:raise ValueError('Inconsistent paired input state')
    m=np.stack(scenes);n=np.stack(counts);g=np.stack(folds)
    if not np.all(n.sum((0,2))==853060):raise ValueError('Incorrect row count')
    if not np.array_equal(m[:,:,0,0],m[:,:,0,1]):raise ValueError('Off gate metrics differ')
    assert sum(np.asarray(calls)[:,1])==n[:,:,1].sum()
    rng=np.random.default_rng(683299)
    # Exactly 427 independent installation draws with replacement, shared across all query rows and both models.
    w=rng.multinomial(len(n),np.full(len(n),1/len(n)),size=5000).astype('d')
    result={'source_order':SRC,'axes':AX,'domain_order':['position_mm','orientation_deg'],'metric_scale':'proportions; entry 0.01 = one percentage point',
        'source_metric_layout':'source_axis_avg_domain and vector_rmse: sources x domains; joint_all_3d is four sources and all XYZ within each domain',
        'installations':len(m),'robot_models':len(set(models)),'unique_physical_observations':int(n[:,0,:].sum()),'record_budget_pairs':int(n.sum()),
        'eligibility_scope':'Per support query fold: all installation translation and rotation, joint offset and compliance present; all load masses hidden.',
        'eligible_record_budget_pairs':int(n[:,:,1].sum()),'eligible_fraction':float(n[:,:,1].sum()/n.sum()),'eligible_folds':int(g.sum()),'all_folds':int(g.size),
        'eligible_installations':int((n[:,:,1].sum(1)>0).sum()),'eligible_by_public_profile':{k:int(n[np.array(profiles)==k,:,1].sum()) for k in sorted(set(profiles))},
        'output_totals_bitwise_equal_on_every_eligible_record_and_all_direct_offgate_checks':True,'eligible_direct_records':int(np.asarray(calls)[:,1].sum()),'offgate_direct_checks':int(np.asarray(calls)[:,0].sum()),
        'maximum_checked_source_sum_roundoff':max_gap,'all_coverage_total_vector_rmse':np.sqrt(np.sum(tot,axis=(0,1)).reshape(2,3).sum(1)/n.sum()).tolist(),
        'ci_rule':reg['bootstrap'],'snapshot':{k:reg[k] for k in ('sha_v5','sha_v6','lock_sha','threshold','seed')}}
    for k,q in [('all',None),('gate_true',1),('gate_false',0)]:
        v=m.sum(2) if q is None else m[:,:,q];cnt=n.sum(2) if q is None else n[:,:,q]
        result[k]={'pooled':aggregate(v.sum(1),cnt.sum(1),w),'budgets':{str(b):aggregate(v[:,i],cnt[:,i],w) for i,b in enumerate(BUDGETS)}}
    put(HERE/'results.json',result)
    put(HERE/'receipt.json',dict(protocol_sha256=dh(HERE/'protocol.json'),results_sha256=dh(HERE/'results.json'),summary_program_sha256=dh(Path(__file__)),scenes=hashes))
    print('Complete',len(n),int(n.sum()),int(n[:,:,1].sum()),flush=True)
if __name__=='__main__':main()

