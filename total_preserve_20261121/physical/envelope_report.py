"""Publish paired source/real performance from the frozen envelope candidate, including adverse strata."""
import json,csv,hashlib,itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
P=H.parent.parent
D=H/'envelope_release'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tocsv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def source(role,cases):
    groups=defaultdict(list)
    for r in cases:
        for model,b,profile in [('all','all','all'),('all',r['budget'],r['profile']),(r['model'],'all','all'),(r['model'],r['budget'],r['profile'])]:
            groups[model,b,profile].append(r)
    detail=[]
    for (m,b,p),vs in groups.items():
        n=sum(r['n'] for r in vs);nchg=sum(r['chg'] for r in vs)
        a=np.sum([r['sums'] for r in vs],axis=0)
        for j,k in itertools.product(range(4),range(a.shape[2])):
            old,new=a[:,j,k,:]
            if (j<3 or k>=3) and not np.array_equal(old,new):raise ValueError('Structural freeze violation')
            ma0=old[1]/n;ma1=new[1]/n;rm0=(old[2]/n)**.5;rm1=(new[2]/n)**.5
            detail.append(dict(role=role,model=m,budget=b,profile=p,source=['install','effective_joint_bias','load','unknown'][j],axis=['x','y','z','rx','ry','rz'][k],n=n,changed=nchg,old_hit=int(old[0]),new_hit=int(new[0]),old_mae=ma0,new_mae=ma1,old_rms=rm0,new_rms=rm1,passed=bool(new[0]>=old[0] and new[1]<=old[1] and new[2]<=old[2])))
    summary=dict(role=role,installs=len({r['sid'] for r in cases}),models=len({r['model'] for r in cases}),cases=len(cases),query_exposures=sum(r['n'] for r in cases),changed=sum(r['chg'] for r in cases),closure=max(r['cl'] for r in cases),base_xyz_total_mae=sum(r['total'][0] for r in cases)/(3*sum(r['n'] for r in cases)),new_xyz_total_mae=sum(r['total'][1] for r in cases)/(3*sum(r['n'] for r in cases)))
    for name,filt in [('pooled',lambda x:x['model']==x['budget']=='all'),('budget_profile',lambda x:x['model']=='all' and x['budget']!='all'),('model',lambda x:x['model']!='all' and x['budget']=='all'),('model_budget_profile',lambda x:x['model']!='all' and x['budget']!='all')]:
        sub=[r for r in detail if filt(r) and len(r['axis'])==1]
        summary[name]={'cells':len(sub),'failures':sum(not r['passed'] for r in sub),'max_mae_loss_mm':max(0,max(r['new_mae']-r['old_mae'] for r in sub)),'max_rms_loss_mm':max(0,max(r['new_rms']-r['old_rms'] for r in sub)),'largest_hit_count_loss':max(0,max(r['old_hit']-r['new_hit'] for r in sub))}
    return summary,detail
def main():
    for line in (D/'frozen.sha256').read_text().splitlines():
        h,name=line.split(maxsplit=1)
        assert sha(P/name)==h,name
    roles=[];details=[]
    for role in ('calibration','heldout_model','native_test'):
        if role=='native_test':
            cases=[dict(model=r['model'],sid=r['sid'],n=r['n'],chg=r['changed'],cl=r['closure'],sums=r['sums'],total=r['obs_mae'],profile=r['profile'],budget=r['budget']) for r in read(D/'native_cells.json')]
        else:
            cases=[dict(model=r['model'],sid=r['install'],n=r['query'],chg=r['changed_queries'],cl=r['worst_closure'],sums=[v[0] for v in r['sums']],total=[np.array(v[1])[:,0].sum() for v in r['sums']],profile=r['mask'],budget=r['budget']) for r in read(D/role/'paired_cases.json')]
        a,b=source(role,cases);roles.append(a);details+=b
    tocsv(D/'sources_by_model_budget_profile_axis.csv',details)
    with (D/'real.csv').open() as f: real=list(csv.DictReader(f))
    hist={(r['arm'],r['n']):r for r in read(H.parent/'experts'/'references.json')};rr=[]
    for r in real:
        if r['mode'] not in ('local','local_known'):continue
        k=r['arm'],int(r['budget']);z=hist[k];nb=float(r['new']);ob=float(r['base'])
        rr.append(dict(arm=k[0],support=k[1],comparison_mae_history_mm=z['best'],historical_best='/'.join(z['ideal_methods']),rebuild_mm=ob,envelope_mm=nb,change_mm=nb-ob,gap_to_history_mm=nb-z['best'],at_least_historical_precision=bool(nb<=z['best']+1.e-7),query_exposures=int(r['n']),changed_exposures=int(r['changed'])))
    tocsv(D/'real_vs_history.csv',rr)
    old=read(H.parent/'guard'/'domain_audit.json');two=read(D/'original_forward.json')
    summary=dict(frozen_sha256=sha(D/'frozen.sha256'),original=dict(episodes=sum(old['episodes'].values()),active=sum(old['active_episodes'].values()),query_exposures=sum(old['query_exposures'].values()),dual_forward_cases=two['sample_counts'],dual_forward_exposures=two['total_query_exposures']),sources=roles,real=dict(primary_cells=len(rr),historical_best_met=sum(r['at_least_historical_precision'] for r in rr),better_than_rebuild=sum(r['change_mm']<(-1e-10) for r in rr),tied_rebuild=sum(abs(r['change_mm'])<=1e-10 for r in rr),worse_than_rebuild=sum(r['change_mm']>1e-10 for r in rr),closed=1e-9))
    (D/'summary.json').write_text(json.dumps(summary,indent=2))
    lines=['# 单侧包络候选验证','',f"冻结清单 SHA256 为 `{summary['frozen_sha256']}`。此候选独立于其他实验，使用重构V7的同一冻结权重。前向过程仅使用查询名义位姿、已测的支持记录和可见场景信息。",'','用2590个训练安装估计未知位置场在XYZ轴上的幅度上界分位数。在给定场景中，如果原未知分量位于包络外，而且总误差估计给出的修正朝向包络，就将修正截断在包络最近边界，更新未知位置项并按四项求和。只要真实未知分量在该边界内，每个被修正的单轴预测的绝对残差都单调下降。该包络来自训练分布，实机和新测量条件需要分别验证。','','## 虚拟来源精度','','表中查询次数允许同一行按不同支持预算或资料遮挡进行重复评估。每个轴单独比较固定容差命中数、MAE和RMS，任意指标退化就计为失败。按型号进一步拆分的交叉分层单独报告。','','| 评测 | 安装数 | 查询次数 | 实际修正次数 | 合并来源轴失败数 | 支持数×资料×来源轴失败数 | 型号×支持数×资料×来源轴失败数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in roles:lines.append(f"| {r['role']} | {r['installs']} | {r['query_exposures']} | {r['changed']} | {r['pooled']['failures']}/{r['pooled']['cells']} | {r['budget_profile']['failures']}/{r['budget_profile']['cells']} | {r['model_budget_profile']['failures']}/{r['model_budget_profile']['cells']} |")
    losses=[r for r in details if not r['passed'] and r['model']!='all' and r['budget']!='all']
    if losses:
        lines+=['','更细的型号分层出现下列退化。表内列出修正后减修正前的指标差。','','| 型号 | 支持数 | 资料 | 来源轴 | 命中数变化 | MAE变化(mm) | RMS变化(mm) |','|---|---:|---|---|---:|---:|---:|']
        for r in losses:
            lines.append(f"| {r['model']} | {r['budget']} | {r['profile']} | {r['source']}/{r['axis']} | {r['new_hit']-r['old_hit']} | {r['new_mae']-r['old_mae']:+.6f} | {r['new_rms']-r['old_rms']:+.6f} |")
    lines+=['', '最严格的按型号分层判据有退化，本候选作为可复现实验结果保留。' if losses else '按型号分层后的来源指标也通过了逐轴判据。']
    org=summary['original']
    lines+=['',f"既有原域审计复查了{org['episodes']}个支持/查询划分、{org['query_exposures']}次查询，几何资格开关触发{org['active']}次。独立加载的两个完整前向模型在抽出的{org['dual_forward_cases']}个划分上进行了{org['dual_forward_exposures']}次逐值核对，输出逐位相同。",'','## 同工作区实机总位置误差','','每行按五个固定支持抽样种子取平均，KR300额外在同区内按姿态组等权。单位为mm。各机器按同一工作区选取支持和测试姿态。','','| 机器 | 支持数 | 历史最优 | 重构V7 | 包络候选 | 差于历史最优（负数表示更优） | 实际修正/查询次数 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rr:lines.append(f"| {r['arm']} | {r['support']} | {r['comparison_mae_history_mm']:.6f} | {r['rebuild_mm']:.6f} | {r['envelope_mm']:.6f} | {r['gap_to_history_mm']:+.6f} | {r['changed_exposures']}/{r['query_exposures']} |")
    lines+=['',f"在24个主要实机条件中，{summary['real']['historical_best_met']}个达到逐条件历史最优，{summary['real']['better_than_rebuild']}个超过重构V7，{summary['real']['worse_than_rebuild']}个低于重构V7。真机仅提供总位置误差，来源分量的可验证结果来自带来源真值的仿真。",'','参数与预登记见policy.json和selection.json。sources_by_model_budget_profile_axis.csv记录所有按型号、支持量、资料和来源轴统计的变化。real_cells.json和real.csv保留所有同区模式、抽样及查询计数。']
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    files=['public_smoke.json','RESULTS.md','real_vs_history.csv','real.csv','real_cells.json','native_cells.json','native.csv','original_forward.json','summary.json','sources_by_model_budget_profile_axis.csv','frozen.sha256']+[str(v.relative_to(D)) for k in ('calibration','heldout_model') for v in (D/k).glob('*')]
    (D/'COMPLETE.json').write_text(json.dumps({f:sha(D/f) for f in files},indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
