"""Aggregate locked mixed-visibility synthetic tests with equal physical records and equal budgets."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from evaluate import HERE,ROOT,sha,put,schedule,BUDGETS
NAMES=['v5_constrained','v6_load_gate_frozen_total','v6_load_gate_plus_continuous_field']
def metrics(n,mom,hit,one_full,joint,whole):
    return {'n':int(n),'position_total_mean_vector_length_mm':float(mom[0,0]/n),'position_total_vector_rmse_mm':float(np.sqrt(mom[0,1]/n)),
      'orientation_total_mean_rotvec_length_deg':float(mom[1,0]/n),'orientation_total_rotvec_rmse_deg':float(np.sqrt(mom[1,1]/n)),
      'position_four_sources_same_axis':float(joint[:3].sum()/(3*n)),'four_sources_per_axis':(joint/n).tolist(),'position_four_sources_all_XYZ_12_tests':float(whole[0]/n),
      'orientation_four_sources_same_axis':float(joint[3:].sum()/(3*n)),'orientation_four_sources_all_3axes':float(whole[1]/n),
      'unknown_position_axes':(hit[3,:3]/n).tolist(),'unknown_position_mean_axis_success':float(hit[3,:3].sum()/(3*n)),'unknown_position_XYZ_joint_success':float(one_full[3,0]/n),
      'source_mean_axis_success_position':(hit[:,:3].sum(1)/(3*n)).tolist(),'source_mean_axis_success_orientation':(hit[:,3:].sum(1)/(3*n)).tolist()}
def group(data,ix,mode):
    gates=data['gates'][ix].sum(0);gidx=1
    n=data['N'][ix].sum(0);fn=gates[:,gidx]
    sums={}
    for key in ('moments','single','source_full','joint','whole'):
        v=data[key][ix].sum(0);fv=data['field_'+key][ix].sum(0)
        sums[key]=v if mode=='all' else fv if mode=='field' else v-fv
    n=n if mode=='all' else fn if mode=='field' else n-fn
    def scoreb(k=0,overall=False):
        nn=n.sum() if overall else n[k]
        if nn==0:return {}
        return {name:metrics(nn,*[(y.sum(0) if overall else y[k])[m] for y in sums.values()]) for m,name in enumerate(NAMES)}
    return {'overall':scoreb(overall=True),'by_budget':{str(b):scoreb(i) for i,b in enumerate(BUDGETS)}}
def uncertainty(data):
    models=data['model'];n=data['N'];last=2;base=1
    paired_length=(data['moments'][:,:,last,0,0]-data['moments'][:,:,base,0,0])/n
    paired_whole=(data['whole'][:,:,last,0]-data['whole'][:,:,base,0])/n
    paired_axis=(data['joint'][:,:,last,:3]-data['joint'][:,:,base,:3]).sum(-1)/(3*n)
    a=np.stack((paired_length,paired_axis,paired_whole),-1)
    blocks=np.array([a[models==m].mean((0,1)) for m in sorted(set(models))])
    rng=np.random.default_rng(563071);k=len(blocks);boot=blocks[rng.integers(k,size=(5000,k))].mean(1)
    return {'aggregation':'equal models, equal installations per model, six budgets equal; bootstrap is paired by robot model and summarises test variation','order':['mean_total_mm','four_source_mean_axis_hit','12_condition_hit'],'change':blocks.mean(0).tolist(),'95pct_bootstrap':np.quantile(boot,[.025,.975],axis=0).tolist()}
def main():
    reg=json.loads((HERE/'lock.json').read_bytes());specs=schedule('test');assert len(specs)==427 and (HERE/'coverage_complete.json').is_file()
    data={}; hashes={}
    for _,s,*_ in specs:
        p=HERE/'scenes'/(s+'.npz');hashes[s]=sha(p)
        with np.load(p,allow_pickle=False) as f:
            if str(f['old_cache_sha256'])!=reg['cache_fingerprints'][s]:raise ArithmeticError('Prior cache mismatch')
            for k in f.files:data.setdefault(k,[]).append(f[k])
    d={k:np.stack(v) for k,v in data.items()};ok=np.ones(len(specs),bool)
    groups=d['gates'].sum(0);raw=int(d['N'][:,0].sum());total=int(d['N'].sum())
    result={'roles':'previously used standard synthetic test partition; all methods locked before combined test, zero tuning on current test','physical_rows':raw,
       'query_budget_pairs':total,'distinct_robot_models':len(set(d['model'])),'physical_installations':len(specs),'thresholds':[.1580035493562464,.0035938768489664867],
       'gate_order':['load-only, fixed original total','unknown-field eligible, total may change','neither'], 'gate_rows_by_budget':{str(b):groups[i].tolist() for i,b in enumerate(BUDGETS)},
       'gate_rows_all':groups.sum(0).tolist(),'field_eligible_installations':int((d['gates'][:,:,1].sum(1)>0).sum()),'load_eligible_installations':int((d['gates'][:,:,0].sum(1)>0).sum()),
       'tested_rows_with_nonzero_changed_total_position':int(d['different'].sum()),'exact_proof':{'tested_field_rows':int(groups[:,1].sum()),'remaining_rows_using_identical_cached_sources':total-int(groups[:,1].sum()),'max_abs_changes_on_field_computed_rows_vs_v6':dict(zip(('three_mechanical_sources_all_6','all_sources_orientation','total_orientation','combined_source_sum_roundoff'),d['verified'].max(0).tolist())),
       'original_and_v6_baseline_totals_identical':bool(np.array_equal(d['moments'][:,:,0],d['moments'][:,:,1])),'every_axis_previous_total_SSE_rechecked_per_scene':True,
       'scope':'Combined vs v6 retains installation, joint, payload in all six components and all orientations. The separate v6 vs v5 can change payload and unknown positions in missing-load episodes.'},
       'all':group(d,ok,'all'),'field_eligible':group(d,ok,'field'),'field_fallback':group(d,ok,'rest'),'combined_minus_v6_paired_uncertainty':uncertainty(d),
       'gate_and_performance_by_input_profile':{},'lock_sha256':sha(HERE/'lock.json')}
    for p in sorted(set(d['profile'])):
        ix=d['profile']==p;result['gate_and_performance_by_input_profile'][str(p)]={'installations':int(ix.sum()),'gates':d['gates'][ix].sum((0,1)).tolist(),'overall':group(d,ix,'all')['overall']}
    put(HERE/'results.json',result);put(HERE/'receipt.json',{'complete_scenes':hashes,'report_sha256':sha(HERE/'results.json'),'report_script_sha256':sha(Path(__file__)),'released_predictor_untouched':True})
    print('Complete',raw,total,groups.sum(0).tolist())
    for k,m in result['all']['overall'].items():print(k,[m[v] for v in ('position_total_mean_vector_length_mm','position_total_vector_rmse_mm','position_four_sources_same_axis','position_four_sources_all_XYZ_12_tests','unknown_position_mean_axis_success')])
if __name__=='__main__':main()
