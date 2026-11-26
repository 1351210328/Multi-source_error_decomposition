"""Build audit-ready E3 tables, retaining common splits, support budgets, seeds and robot units."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'v003'))
from real_data import ROBOTS,BUDGETS,SEEDS,frozen_manifest
from env_check import environment
HIST={'UR5':[.1911,.1953,.1735],'R2700':[.3780,.4878,.3279],'R3100':[.1483,.1104,.1101],'R3330':[.1412,.1999,.1125]}
def paths(robot,n,seed,runs):
    v=ROOT/'v003'/'runs';small=v/'statistical_mlp'
    out={d.name:d/f'{robot}_n{n}_s{seed}.npz' for d in small.iterdir() if d.is_dir()}
    out['link_prior_untrained']=ROOT/'v004'/'runs'/'initial_physical_prior'/f'{robot}_n{n}_s{seed}.npz'
    aff=ROOT/'v005'/'runs'/'initial_affine_prior'
    if (aff/'summary.json').exists():out['affine_link_prior_untrained']=aff/f'{robot}_n{n}_s{seed}.npz'
    for ad in sorted(v.glob('*_adaptation')):
        if (ad/'finished.json').exists():
            for mode in ('scratch_conditional','virtual_finetuned'):
                out[ad.name+'_'+mode]=ad/mode/f'{robot}_n{n}_s{seed}.npz'
    out.update({d.name:d/f'{robot}_n{n}_s{seed}.npz' for d in runs})
    name=f'gtpn_{n}_seed_{seed}' if robot=='UR5' else f'gtpn_{robot}_{n}_seed_{seed}'
    out['gtpn_same_budget']=v/name/'development.npz'
    if n==64:
        pooled=ROOT/'v006'/'runs'/'ensemble_dev'
        if (pooled/'ensemble_summary.json').exists():out['gtpn_five_initializations']=pooled/f'{robot}_n64_s{seed}.npz'
        elif robot=='UR5':
            pooled=ROOT/'v006'/'runs'/'ur5_ensemble_dev'
            if (pooled/'ensemble_summary.json').exists():out['gtpn_five_initializations']=pooled/f'{robot}_n64_s{seed}.npz'
    if robot=='UR5' and n==436:out['gtpn_full_pool']=v/f'gtpn_full_seed_{seed}'/'development.npz'
    return out
def write_rows(path,rows):
    cols=list(rows[0])
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
def execute(out,runs):
    out.mkdir()
    allrows=[];missing=[];summaries=[];digests={}
    m=frozen_manifest();rng=np.random.default_rng(79191);R=10000
    for robot in ROBOTS:
        ids=m[robot]['partitions']['development']; group_id=[m[robot]['group_id'][i] for i in ids]
        ug,inverse=np.unique(group_id,return_inverse=True);ng=len(ug);counts=np.bincount(inverse)
        seed_indices=rng.integers(len(SEEDS),size=(R,len(SEEDS)));freq=rng.multinomial(ng,np.ones(ng)/ng,size=R)
        for n in list(BUDGETS)+([436] if robot=='UR5' else []):
            residuals={}; seen={}
            for seed in SEEDS:
                items=paths(robot,n,seed,runs)
                for method,f in items.items():
                    if n==436 and method!='gtpn_full_pool':continue
                    if method in ('geometric_ridge','hybrid_ridge') and robot!='UR5':continue
                    if not f.exists():missing.append((method,robot,n,seed));continue
                    d=np.load(f)
                    if list(d['ids'])!=ids:raise ValueError(f)
                    a=d['pred']-d['truth'];digests[str(f.relative_to(ROOT.parent))]=hashlib.sha256(f.read_bytes()).hexdigest()
                    absmean=np.mean(abs(a),axis=0)
                    row={'method':method,'robot':robot,'support_observations':n,'support_seed':seed,'n_query_records':len(ids),'n_query_pose_groups':ng,'mae_x_mm':absmean[0],'mae_y_mm':absmean[1],'mae_z_mm':absmean[2],'mae_macro_mm':absmean.mean(),'vector_rmse_mm':np.sqrt(np.mean(np.sum(a*a,axis=1))),'p95_norm_mm':np.quantile(np.linalg.norm(a,axis=1),.95)}
                    row.update({f'rmse_{axis}_mm':v for axis,v in zip('xyz',np.sqrt(np.mean(a*a,0)))})
                    allrows.append(row)
                    residuals.setdefault(method,[]).append(np.bincount(inverse,weights=np.abs(a).mean(1)))
            def boot(loss):
                groupmeans=np.mean(loss[seed_indices],axis=1)
                return np.einsum('ij,ij->i',groupmeans,freq)/(freq@counts)
            loss_gtpn=residuals.get('gtpn_same_budget')
            refdist=boot(np.array(loss_gtpn)) if loss_gtpn is not None and len(loss_gtpn)==5 else None
            ens_loss=residuals.get('gtpn_five_initializations')
            ens_dist=boot(np.array(ens_loss)) if ens_loss is not None and len(ens_loss)==5 else None
            for method,ls in residuals.items():
                if len(ls)!=5:continue
                vals=boot(np.array(ls))
                rows=[r for r in allrows if r['method']==method and r['robot']==robot and r['support_observations']==n]
                point={k:np.mean([z[k] for z in rows]) for k in ('mae_x_mm','mae_y_mm','mae_z_mm','mae_macro_mm','rmse_x_mm','rmse_y_mm','rmse_z_mm','vector_rmse_mm','p95_norm_mm')}
                prev=float(np.mean(HIST[robot])); ratio=vals/refdist if refdist is not None else None
                summaries.append({'method':method,'robot':robot,'support_records':n,**point,'macro_mae_ci2p5_mm':np.quantile(vals,.025),'macro_mae_ci97p5_mm':np.quantile(vals,.975),'relative_to_historical_mean':point['mae_macro_mm']/prev,'historical_110pct_marker_mm':1.1*prev,'paired_ratio_vs_same_budget_gtpn':np.mean(ls)/np.mean(loss_gtpn) if ratio is not None else None,'paired_ratio_upper95':np.quantile(ratio,.95) if ratio is not None else None,'ratio_vs_init_ensemble':float(np.mean(ls)/np.mean(ens_loss)) if ens_dist is not None else None,'ratio_vs_init_ensemble_upper95':float(np.quantile(vals/ens_dist,.95)) if ens_dist is not None else None})
    write_rows(out/'seed_level.csv',allrows);write_rows(out/'summary.csv',summaries)
    (out/'provenance.json').write_text(json.dumps({'split':'development','bootstrap_draws':R,'seed':79191,'sampling':'seed x grouped query poses, paired across methods','missing_artifacts':missing,'included_prediction_hashes':digests,'environment':environment(),'code':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=1)+'\n')
    def cell(x):return '—' if x is None else f'{x:.4f}'
    methods=sorted({s['method'] for s in summaries})
    lines=['# 实机开发集比较','', '同一固定场景的64条支持记录，五种子宏轴 MAE，单位 mm。历史文稿均值和现行同预算 GTPN 各自独立报告。该表比较开发候选。','','| 方法 | UR5 | KR210 R2700-2 | KR210 R3100 | KR240 R3330 |','|---|---:|---:|---:|---:|']
    lines.append('| 第一篇各轴正均值的均值 | '+' | '.join(cell(float(np.mean(HIST[r]))) for r in ROBOTS)+' |')
    for method in methods:
        vals=[next((s['mae_macro_mm'] for s in summaries if s['method']==method and s['robot']==r and s['support_records']==64),None) for r in ROBOTS]
        if any(v is not None for v in vals):lines.append('| '+method+' | '+' | '.join(map(cell,vals))+' |')
    lines+=['','各轴MAE、向量RMSE、范数P95、所有预算及成对区间见 `summary.csv`。种子级结果见 `seed_level.csv`。区间描述同一实测安装实例内的支持抽样与姿态组变化。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--extra-dev-dirs',nargs='*',type=Path,default=[])
    a=p.parse_args();runs=[d for d in sorted((ROOT/'v003'/'runs').glob('*_dev')) if (d/'summary.json').exists()]+a.extra_dev_dirs;execute(a.output,runs)
