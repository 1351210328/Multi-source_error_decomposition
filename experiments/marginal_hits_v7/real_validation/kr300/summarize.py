"""Pose-balanced external endpoints and direct V7 versus archived V3 on identical queries."""
import csv
from collections import defaultdict
import json
import sys
from pathlib import Path
import numpy as np
from run import local_tasks,require_same_workspace,HERE,BASE,ROOT,read,write,sha,stable,data,pair_ids,query_ids

def dump_csv(name,rows):
    tmp=HERE/(name+'.tmp')
    with tmp.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(HERE/name)
def main():
    db=data();tasks=local_tasks();prot=sha(HERE/'protocol.json');groups=defaultdict(list);details=[];files={};all_exact=True;max_closure=0.;total_rows=0;max_diff_v3=0.
    for key,it in tasks.items():
        f=HERE/'cells'/(key+'.npz');files[key]=sha(f)
        with np.load(f,allow_pickle=False) as a:
            gids=a['query_groups'];ids=a['ids'];mass=a['masses'];truth=a['truth'];v7=a['total'][:,:3];v3=a['old_v3']
            assert str(a['protocol_sha'])==prot and np.array_equal(a['support'],it['support_ids']) and np.array_equal(db['group'][ids],gids)
            require_same_workspace(db,it['workspace'],a['support'],ids)
            assert np.array_equal(query_ids(db,it['workspace'],it['mode']),ids)
            assert np.array_equal(truth,db['observed'][ids]-db['nominal'][ids])
            all_exact=all_exact and bool(a['exact_all_v7_v6']);max_closure=max(max_closure,float(a['max_abs_closure']));total_rows+=len(ids)
            max_diff_v3=max(max_diff_v3,float(np.max(np.abs(v7-v3))))
        w,mode,n,seed=[it[k] for k in ('workspace','mode','budget','seed')]
        eligible=(~np.isin(mass,[4.,120.])) if mode=='middle_mass_transfer' else np.ones(len(ids),bool)
        group_unique,ixg=np.unique(gids[eligible],return_inverse=True);nper=np.bincount(ixg)
        pairs=pair_ids(db,ids);mass_pair=(min if mode=='middle_mass_transfer' else max)(pairs);id2loc={i:k for k,i in enumerate(ids)}
        left,right=np.asarray([[id2loc[i],id2loc[j]] for i,j in pairs[mass_pair]]).T
        if not np.all(gids[left]==gids[right]) or not np.all(mass[left]==4.) or not np.all(mass[right]==mass_pair):raise ArithmeticError('Invalid pair')
        group_mae=[];pair_r2=[];xyzabs=[];norm=[];norm_sq=[]
        for name,y in [('v7',v7),('historical_v3',v3)]:
            e=y-truth
            per_pose=np.bincount(ixg,weights=np.abs(e[eligible]).mean(1))/nper
            dr=e[right]-e[left];pair=(dr*dr).sum(1)
            group_mae.append(per_pose);pair_r2.append(pair)
            xyzabs.append(np.abs(e[eligible]).mean(0));vlen=np.linalg.norm(e[eligible],axis=1);norm.append(vlen.mean());norm_sq.append(np.square(vlen).mean())
            details.append(dict(key=key,workspace=w,mode=mode,budget=n,seed=seed,model=name,
                queried_rows=len(ids),endpoint_rows=int(eligible.sum()),endpoint_groups=len(group_unique),reference_kg=4.,comparison_kg=mass_pair,pairs=len(left),
                group_balanced_xyz_mae_mm=per_pose.mean(),row_xyz_mae_mm=float(np.abs(e[eligible]).mean()),mean_vector_residual_mm=float(vlen.mean()),row_vector_rms_mm=float(np.sqrt(norm_sq[-1])),paired_vector_rms_mm=float(np.sqrt(pair.mean()))))
        groups[w,mode,n].append(dict(mae=np.array(group_mae),pair=np.array(pair_r2),xyz=np.array(xyzabs),norm=norm,norm_sq=norm_sq,n=len(ids),used=int(eligible.sum()),ng=len(group_unique),npair=len(left),middle=mass_pair))
    with (BASE/'paired_pose_intervals.csv').open() as fp:
        baselines={(int(r['workspace']),r['mode'],int(r['support']),r['metric']):float(r['candidate_mm']) for r in csv.DictReader(fp) if r['reference']=='parent'}
    rows=[];discrepancy=0.
    for (w,mode,n),sets in sorted(groups.items()):
        assert len(sets)==5
        get=lambda k:np.mean([d[k] for d in sets],axis=0)
        post=get('mae');paired=get('pair')
        avg=post.mean(1);load=np.sqrt(paired.mean(1))
        discrepancy=max(discrepancy,abs(avg[1]-baselines[w,mode,n,'group_balanced_XYZ_MAE']),abs(load[1]-baselines[w,mode,n,'paired_delta_vector_RMSE']))
        rng=np.random.default_rng(int(stable('kr300-ci',w,mode,n)[:12],16));intervals=[]
        for arr,rm in [(post,False),(paired,True)]:
            sample=rng.integers(0,arr.shape[1],(2000,arr.shape[1]))
            bs=arr[:,sample].mean(2)
            if rm:bs=np.sqrt(bs)
            intervals.append(np.quantile(bs[0]-bs[1],[.025,.975]))
        r=sets[0];rows.append(dict(workspace=w,mode=mode,support=n,seeds=len(sets),distinct_poses_in_support=n//2,query_rows=r['n'],endpoint_rows=r['used'],endpoint_groups=r['ng'],paired_poses=r['npair'],reference_load_kg=4.,compared_load_kg=r['middle'],v7_mae_mm=avg[0],historical_v3_mae_mm=avg[1],v7_minus_v3_mae_paired95lo=intervals[0][0],v7_minus_v3_mae_paired95hi=intervals[0][1],v7_paired_load_rmse_mm=load[0],historical_v3_paired_load_rmse_mm=load[1],v7_minus_v3_paired_load_rmse_paired95lo=intervals[1][0],v7_minus_v3_paired_load_rmse_paired95hi=intervals[1][1],v7_X_mae_row_mm=get('xyz')[0,0],v7_Y_mae_row_mm=get('xyz')[0,1],v7_Z_mae_row_mm=get('xyz')[0,2],v7_mean_vector_residual_mm=get('norm')[0],v7_vector_rms_row_mm=np.sqrt(get('norm_sq')[0])))
    assert len(rows)==32 and len(files)==160 and all_exact and discrepancy<1e-10
    dump_csv('scores_by_cell.csv',details);dump_csv('scores_by_workspace_budget_mode.csv',rows)
    out=dict(method='V7 from public release, direct prediction',checkpoint=read(HERE/'protocol.json')['checkpoint'],all_cells=len(files),query_predictions_including_repeated_support_draws_and_modes=total_rows,v7_v6_six_coordinates_identical_every_row=all_exact,max_abs_closure_all_six=max_closure,historical_primary_metric_reproduction_max_abs_mm=discrepancy,v7_minus_v3_max_abs_position_coordinate_mm=max_diff_v3,workspace_groups={str(w):{r:int(np.unique(db['group'][(db['roles']==r)&(db['ws']==w)]).size) for r in ['query','support','technical']} for w in (1,2)},scores=rows,limits='World designation means fixed axes of this dataset. Inference does not estimate or demonstrate independent workstation-world registration. Instrument measured XYZ only. Results quantify total position and paired displacement response; sources and orientation have no experimental labels. Same historical public dataset, one robot/two subworkspaces, group-separated queries and support.')
    write(HERE/'results.json',out)
    write(HERE/'receipt.json',dict(weights=out['checkpoint'],protocol_sha256=prot,results_sha256=sha(HERE/'results.json'),cells_sha256=files,files={name:sha(HERE/name) for name in ('run.py','summarize.py','scores_by_cell.csv','scores_by_workspace_budget_mode.csv')}))
    print(json.dumps([r for r in rows if r['mode']=='local_known' and r['support']==64],indent=2))
if __name__=='__main__':main()

