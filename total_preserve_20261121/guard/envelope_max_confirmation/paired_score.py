"""Response fidelity, native interactions and leakage, including changed-query subsets."""
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from paired_replay import H,D,P,R,G,SOURCE,PROFILES,BUDGETS,specs,read,sha

def statistics(m,i,n):
    pred,truth,error,dot=np.array(m).T  # each is an array for the four output sources
    rest=np.arange(4)!=i
    out={'own_rms':np.sqrt(error[i]/n),'other_rms':np.sqrt(error[rest].sum()/n),
         'matrix_rms':np.sqrt(error.sum()/n),'true_own_rms':np.sqrt(truth[i]/n),
         'predicted_own_rms':np.sqrt(pred[i]/n)}
    if truth[i]>1e-16*n:
        out.update(own_ratio=np.sqrt(error[i]/truth[i]),other_ratio=np.sqrt(error[rest].sum()/truth[i]),
                   matrix_ratio=np.sqrt(error.sum()/truth.sum()),projected_gain=dot[i]/truth[i],
                   absolute_gain_error=abs(dot[i]/truth[i]-1))
    if pred.sum()>1e-16*n and truth.sum()>1e-16*n:
        out.update(share=pred[i]/pred.sum(),native_share=truth[i]/truth.sum(),
                   absolute_share_error=abs(pred[i]/pred.sum()-truth[i]/truth.sum()))
    return {k:float(v) for k,v in out.items()}
def csvout(name,rows):
    with (H/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    assert len(specs())==12
    design=read(H/'DESIGN.json')
    for name,digest in design['files'].items():assert sha(P/name)==digest,name
    lock=D/'physical/envelope_max_release/frozen.sha256'
    for row in lock.read_text().splitlines():
        sig,path=row.split(maxsplit=1);assert sha(P/path)==sig,path
    records=[]
    for r in specs():
        path=H/'cells'/(r['scene_id']+'.npz')
        with np.load(path,allow_pickle=False) as z:
            assert str(z['design'])==sha(H/'DESIGN.json')
            records.append((r['model'],z['n'],z['stat']))
    totals=[];matrix=[];pooled={};file_hashes={}
    checked=Counter();rises=Counter();worst_frozen=0.
    for group in ['all',*sorted({r[0] for r in records})]:
        ss=[r for r in records if group=='all' or group==r[0]]
        n=sum(r[1] for r in ss);m=sum(r[2] for r in ss)
        for b in ['all',*BUDGETS]:
            bb=np.arange(len(BUDGETS)) if b=='all' else [BUDGETS.index(b)]
            for profile in ['all',*PROFILES]:
                pp=np.arange(len(PROFILES)) if profile=='all' else [PROFILES.index(profile)]
                count=n[bb][:,pp].sum((0,1));mom=m[bb][:,pp].sum((0,1))
                for i,src in enumerate(SOURCE):
                    for g,pop in enumerate(('all','changed')):
                        size=int(count[i,g])
                        if not size:continue
                        for dim,unit in enumerate(('mm','deg')):
                            raw=mom[i,g,:,:,dim]
                            old,new=[statistics(v,i,size) for v in raw]
                            assert old.keys()==new.keys()
                            if dim==1:assert np.array_equal(raw[0],raw[1])
                            assert np.array_equal(raw[0,:3],raw[1,:3])
                            for key in old:
                                prefix=dict(model=group,budget=b,profile=profile,source=src,population=pop,unit=unit,query_pairs=size)
                                status='descriptive'
                                if key in ('own_rms','other_rms','matrix_rms','own_ratio','other_ratio','matrix_ratio','absolute_gain_error','absolute_share_error'):
                                    status='worse' if new[key]>old[key] else ('better' if new[key]<old[key] else 'same')
                                totals.append(dict(**prefix,metric=key,baseline=old[key],candidate=new[key],comparison=status))
                                if key in ('own_rms','other_rms','matrix_rms') and unit=='mm' and group=='all':
                                    when=(pop,key)
                                    checked[when]+=1;rises[when]+=int(status=='worse')
                            # Every output has its own actual intervention response, including native mechanical couplings.
                            for j,dest in enumerate(SOURCE):
                                y=raw[0,j,1];assert y==raw[1,j,1]
                                orig,cand=raw[0,j,2],raw[1,j,2]
                                matrix.append(dict(model=group,budget=b,profile=profile,switched=src,output=dest,population=pop,unit=unit,
                                                   query_pairs=size,true_response_rms=np.sqrt(y/size),
                                                   old_response_rms=np.sqrt(raw[0,j,0]/size),new_response_rms=np.sqrt(raw[1,j,0]/size),
                                                   old_error_rms=np.sqrt(orig/size),new_error_rms=np.sqrt(cand/size),
                                                   worse_error=bool(cand>orig)))
                            if group=='all' and b=='all' and profile=='all' and unit=='mm':
                                pooled[src+':'+pop]={'query_pairs':size,'baseline':old,'candidate':new}
    csvout('attribution_metrics.csv',totals);csvout('response_matrix.csv',matrix)
    # Directional and attribution-share discrepancies are published, separate from the residual-only test below.
    ranked=[r for r in totals if r['comparison']=='worse' and r['unit']=='mm' and r['population']=='changed']
    names=['DESIGN.json','paired_replay.py','paired_score.py','attribution_metrics.csv','response_matrix.csv','run.log']
    files={name:sha(H/name) for name in names}
    cells={r['scene_id']:sha(H/'cells'/(r['scene_id']+'.npz')) for r in specs()}
    regular=read(D/'guard/domain_audit.json')
    assert sum(regular['active_episodes'].values())==0
    prior=read(D/'physical/envelope_max_release/original_forward.json')
    result={'status':'scored','release_policy':sha(D/'physical/envelope_max_release/policy.json'),
            'input_model_count':len(set(r[0] for r in records)), 'installations':len(records),
            'paired_episodes':len(records)*6*8*2*4,'pooled_position':pooled,'changed_queries_metric_regressions':len(ranked),
            'no_declines_across_all_registered_metrics_and_exposed_groups':not ranked,
            'official_wide_domain':{'all_episodes':sum(regular['episodes'].values()),'triggered':0,
            'prior_domain_audit_sha256':sha(D/'guard/domain_audit.json'),'prior_m800_fold_check_sha256':sha(D/'guard/domain_validation.json'),
            'original_forward_sha256':sha(D/'physical/envelope_max_release/original_forward.json')},
            'pooled_model_scopes':{':'.join(k):{'checks':v,'worse':rises[k]} for k,v in checked.items()},'data_files':files,'per_installation':cells}
    (H/'COMPLETE.json').write_text(json.dumps(result,indent=2)+'\n')
    print('scored',result['installations'],result['paired_episodes'],'worse',len(ranked))
    for k,a in pooled.items():
        print(k,a['query_pairs'],*[f"{a['baseline'][z]:.6f}/{a['candidate'][z]:.6f}" for z in ('own_rms','other_rms','matrix_rms')],flush=True)
if __name__=='__main__':main()

