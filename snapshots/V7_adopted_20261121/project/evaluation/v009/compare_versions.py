"""Report all paired v009/v011 source metrics and unresolved absolute mass status."""
from pathlib import Path
from collections import Counter
import argparse,json,math
import numpy as np
SOURCES=('installation','joint','payload','unknown')
def metrics(row):
    s=row['scores'];data={}
    data['total_pos_mm']=s['position_vector_rmse_mm']
    key=next(k for k in s if 'geodesic' in k and 'rmse' in k)
    data['total_attitude_deg']=s[key]
    for source in SOURCES:
        data[source+'_pos_mm']=s['sources'][source]['error_position_rmse_mm'];data[source+'_rotvec_deg']=s['sources'][source]['error_rotvec_rmse_deg']
    h=[m for m in row['working_mass_estimates'] if not m['known']]
    if h:
        data['hidden_working_mass_mae_kg']=np.mean([abs(m['working_estimate_kg']-m['ground_truth_kg']) for m in h])
        data['hidden_working_mass_mae_fraction']=np.mean([abs(m['working_estimate_kg']-m['ground_truth_kg'])/m['reference_kg'] for m in h])
    return data
def summarize(path):
    cfg=json.loads((path/'config.json').read_text());rows=[json.loads(l) for l in (path/'metrics.jsonl').read_text().splitlines()]
    if len(rows)!=json.loads((path/'finished.json').read_text())['episodes']:raise ValueError('Incomplete rows')
    table={};unc={}
    for p,mode in sorted({(r['poses'],r['mode']) for r in rows}):
        selected=[r for r in rows if (r['poses'],r['mode'])==(p,mode)];label=f'{p}_{mode}';d=[metrics(r) for r in selected];table[label]={k:np.mean([m[k] for m in d]) for k in d[0]}
        statuses=Counter();amb=Counter();num_amb=0
        for r in selected:
            hidden=[x for x in r['working_mass_estimates'] if not x['known']]
            statuses.update(v['status'] for v in hidden)
            if (r['mass_data_nullity'] or 0)>0:
                num_amb+=1;amb.update(v['status'] for v in hidden)
        unc[label]={'episodes':len(selected),'all_hidden_groups_public_status':dict(statuses),'episodes_with_projected_mass_nullity':num_amb,'hidden_status_in_rank_deficient_episodes':dict(amb),'local_rank_and_nullity_histogram':dict(Counter(str((r['mass_data_rank'],r['mass_data_nullity'])) for r in selected))}
    return cfg,rows,table,unc
def run(base,proposal,dest):
    bname=json.loads((base/"config.json").read_text())["model"];pname=json.loads((proposal/"config.json").read_text())["model"]
    left=summarize(base);right=summarize(proposal)
    L={(r['scene'],r['seed'],r['poses'],r['mode']):r for r in left[1]};R={(r['scene'],r['seed'],r['poses'],r['mode']):r for r in right[1]}
    if set(L)!=set(R) or not all(L[k]['support_sha256']==R[k]['support_sha256'] and L[k]['query_sha256']==R[k]['query_sha256'] for k in L):raise ValueError('Inputs not matched')
    rng=np.random.default_rng(72031);delta={}
    for label in right[2]:
        num,mode=label.split('_',1);keys=[k for k in R if k[2]==int(num) and k[3]==mode]
        # Resample physical installations, then paired support draws inside each sampled installation.
        scenes=sorted({k[0] for k in keys});seeds=sorted({k[1] for k in keys});ns=len(scenes);nseed=len(seeds)
        rr=rng.integers(ns,size=(5000,ns));ss=rng.integers(nseed,size=(5000,ns,nseed))
        delta[label]={}
        for field in right[2][label]:
            mat=np.array([[metrics(R[(sid,c,int(num),mode)])[field]-metrics(L[(sid,c,int(num),mode)])[field] for c in seeds] for sid in scenes])
            dist=mat[rr[:,:,None],ss].mean((1,2));delta[label][field]={'proposal_minus_reference':float(mat.mean()),'paired_ci95':np.quantile(dist,[.025,.975]).tolist()}
    dest.mkdir(parents=True)
    summary={'verified_pairing':True,'scope':'Unseen strict simulator development installations; no external or locked test observations','rows_per_version':len(R),'reference_name':bname,'proposal_name':pname,'reference':left[2],'proposal':right[2],'reference_public_status':left[3],'proposal_public_status':right[3],'difference':delta,'proposal_independence':json.loads((proposal/'checks.json').read_text()),'reference_independence':json.loads((base/'checks.json').read_text()),'proposal_trained_pair_logs':right[0]['learned_pair_parameters']}
    (dest/'summary.json').write_text(json.dumps(summary,indent=1)+'\n')
    line=['# 相同支持集的严格虚拟开发对照','',f'{bname} 与 {pname}。12个严格开发安装实例，每实例两份支持抽样；同一条件下两个版本的支持和查询指纹一致。每任务64条支持和32条查询。表内数值是各安装与抽样的任务向量 RMSE 算术平均。','','| 支持姿态数／可见条件 | 参照负载位置 mm | 待评负载位置 mm | 参照→待评 总位置 mm | 参照→待评 总姿态角 ° |','|---|---:|---:|---:|---:|']
    for k in right[2]:
        a,b=left[2][k],right[2][k];line.append(f"| {k} | {a['payload_pos_mm']:.4f} | {b['payload_pos_mm']:.4f} | {a['total_pos_mm']:.4f} → {b['total_pos_mm']:.4f} | {a['total_attitude_deg']:.5f} → {b['total_attitude_deg']:.5f} |")
    line+=['','四项位置及旋转向量指标、总姿态角、负载补全绝对误差，以及机器人物理安装与抽样的成对不确定区间均在同目录 summary.json。隐藏质量的 working estimate 是模型用于前向的数值；未解状态单独计数。对比质量秩未满时，报告局部秩和实际对外状态。']
    (dest/'README.md').write_text('\n'.join(line)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--proposal',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.reference,a.proposal,a.output)
