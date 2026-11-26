"""Aggregate raw V8 metric sums, retaining every budget, visibility, robot and intervention."""
from pathlib import Path
from collections import defaultdict
import csv,json
import numpy as np
from .conditions import V,read,sha,panel,masks,KINDS
from .score import SOURCES,AXES,TOL,dump
from V8.training.bridge import BUDGETS
NAMES=('重训主干','V8候选')
def arrs(data):
    return {k:z.copy() for k,z in data.items() if k in ('n','source','total','geodesic','gate','changed','maxclosure','effect','source_axis_worse')}
def aggregate(to,entry):
    if not to:to.update(arrs(entry));return
    for k in to:
        if k=='maxclosure':np.maximum(to[k],entry[k],out=to[k])
        else:to[k]+=entry[k]
def ratio(n,d):return float(n/d) if d>1e-18 else None
def rootratio(n,d):return None if d<=1e-18 else float(np.sqrt(n/d))
def effect_metrics(c,sw):
    p,t,e,d=c.T;other=np.arange(4)!=sw
    return [rootratio(e[sw],t[sw]),rootratio(e[other].sum(),t[sw]),rootratio(e.sum(),t.sum()),ratio(d[sw],t[sw]),ratio(p[sw],p.sum()),ratio(t[sw],t.sum())]
def source_summary(d,ib,ip,iv,im):
    n=int(d['n'][ib,ip,iv].sum());s=d['source'][ib,ip,iv,im];t=d['total'][ib,ip,iv,im]
    if s.ndim==4:s=s.sum(0);t=t.sum(0)
    t_obs=t[1];s3=s[:,:3];s_ang=s[:,3:]
    return dict(query_exposures=n,pooled_hit=float(s3[:,:,0].sum()/(12*n)),source_hits=(s3[:,:,0].sum(1)/(3*n)).tolist(),source_pos_vector_rms=np.sqrt(s3[:,:,2].sum(1)/n).tolist(),source_orientation_vector_rms=np.sqrt(s_ang[:,:,2].sum(1)/n).tolist(),observed_total_pos_axis_mae=float(t_obs[:3,1].sum()/(3*n)),observed_total_pos_vector_rms=float(np.sqrt(t_obs[:3,2].sum()/n)),observed_total_orientation_vector_rms=float(np.sqrt(t_obs[3:,2].sum()/n)))
def summarize(name,signature):
    root=V/name;profiles=masks(name);variants=KINDS[name];rs=panel(name);groups=defaultdict(dict)
    unique=0;scored=[];inputs=[];foldbad=defaultdict(lambda:np.zeros((len(variants),4,6),dtype=np.int64))
    for r in rs:
        sid=r['scene_id'];file=root/'cells'/f'{sid}.npz'
        with np.load(file,allow_pickle=False) as z:
            assert str(z['signature'])==signature and str(z['model'])==r['model']
            item=arrs(z);fd=z['fold_source_moment_delta'];bad=(fd[...,0]<0)|(fd[...,1]>0)|(fd[...,2]>0)
            foldbad[r['role']]+=bad.sum((0,1,3))
            for group in [('all','all'),(r['role'],'all'),(r['role'],r['model'])]:aggregate(groups[group],item)
            n0=int(z['n'][0,0,0]);assert np.all(z['n']==n0)
            unique+=n0;scored.append(dict(scene=sid,model=r['model'],role=r['role'],unique_records=n0,cell_sha=sha(file)))
            receipt=(V/'generation' if name=='studies' else root/'generated')/'receipts'/f'{sid}.json'
            inp=read(receipt);assert inp['rows']==n0 and inp['native']['native_replay']==1000 and inp['frame']=='world'
            inputs.append(dict(scene=sid,receipt=sha(receipt),arrays=inp['sha256'][f'arrays/{sid}.npz']))
    core=[];inter=[];cube=[];headers=['population','model','budget','mask','variant','predictor','source','axis','n','hit_fraction','MAE','RMS']
    with (root/'axis_accuracy.csv').open('w',newline='') as f,(root/'total_accuracy.csv').open('w',newline='') as tf,(root/'source_response.csv').open('w',newline='') as ef:
        w=csv.writer(f);w.writerow(headers);tw=csv.writer(tf);tw.writerow(['population','model','budget','mask','variant','predictor','target','n','position_axis_mae_mm','position_vector_rms_mm','orientation_vector_rms_deg','orientation_geodesic_rms_deg','max_closure'])
        ew=csv.writer(ef);ew.writerow(['population','model','budget','mask','switched','predictor','space','n','own_error_ratio','other_error_ratio','all_error_ratio','projected_gain','predicted_own_share','true_own_share'])
        for (role,model),d in sorted(groups.items()):
            for ip,profile in enumerate(profiles):
                for ib,b in [*enumerate(BUDGETS),(slice(None),'all')]:
                    for iv,v in enumerate(variants):
                        n=int(d['n'][ib,ip,iv].sum())
                        for im,method in enumerate(NAMES):
                            s=d['source'][ib,ip,iv,im];t=d['total'][ib,ip,iv,im];ge=d['geodesic'][ib,ip,iv,im]
                            if b=='all':s=s.sum(0);t=t.sum(0);ge=ge.sum(0)
                            for j,src in enumerate(SOURCES):
                                for a,axis in enumerate(AXES):
                                    h,ae,se=s[j,a];w.writerow([role,model,b,profile,v,method,src,axis,n,h/n,ae/n,np.sqrt(se/n)])
                            for k,target in enumerate(('conditional','observed')):
                                tw.writerow([role,model,b,profile,v,method,target,n,t[k,:3,1].sum()/(3*n),np.sqrt(t[k,:3,2].sum()/n),np.sqrt(t[k,3:,2].sum()/n),np.sqrt(ge[k]/n),d['maxclosure'][ib,ip,iv,im].max()])
                            if model=='all' and profile=='position_only' and v not in ('off0','off1','off2','off3'):
                                cell=dict(role=role,budget=b,variant=v,method=method,**source_summary(d,ib,ip,iv,im));core.append(cell)
                    if name=='external_m800':continue
                    for j,source in enumerate(SOURCES):
                        for im,method in enumerate(NAMES):
                            c=d['effect'][ib,ip,j,im]
                            if b=='all':c=c.sum(0)
                            for k,space in enumerate(('position','orientation')):
                                v=effect_metrics(c[:,k],j);ew.writerow([role,model,b,profile,source,method,space,n,*v])
                                if model=='all' and b=='all' and profile=='position_only' and space=='position':
                                    inter.append(dict(role=role,source=source,method=method,own=v[0],others=v[1],all=v[2],gain=v[3],predicted_share=v[4],true_share=v[5]))
    for role,v in sorted(foldbad.items()):
        d=groups[role,'all']
        for i,s in enumerate(variants):
            cube.append(dict(role=role,variant=s,gate_true_folds=int(d['gate'][:,:,i].sum()),changed_query_exposures=int(d['changed'][:,:,i].sum()),strictly_worse_source_axis_predictions=int(d['source_axis_worse'][:,:,i].sum()),failed_individual_scene_fold_profile_budget_source_axis_cells=int(v[i].sum())))
    total=groups['all','all'];out={'panel':name,'signature':signature,'unique_observations':unique,'sites':len(rs),'models':len({r['model'] for r in rs}),'query_exposures':int(total['n'].sum()),'closure_max':float(total['maxclosure'].max()),'source_tolerance':TOL.tolist(),'paired_preservation':cube,'position_only':core,'position_only_interventions_all_budgets':inter,'manifest':scored,'inputs':inputs,'output_hashes':{f:sha(root/f) for f in ('axis_accuracy.csv','total_accuracy.csv','source_response.csv','SCORE_DESIGN.json','SCORING_LOCK.json')}}
    dump(root/'COMPLETE.json',out)
    desc={'studies':'43 个型号的配对单来源干预和误差规律替换','challenges':'12 个独立局部安装的位姿参照错配与干预','external_m800':'训练及正式留出范围外 FANUC M-800/60-20B'}[name]
    outl=[f'# V8 {desc}','','汇总使用当轮重新训练的权重。总位置与位置分量均采用世界坐标，位置用 mm、姿态用度。以下采用只提供测量位置的支持条件，将六档支持预算合并。相同记录可在多档预算重复计分。','',f'本面板有 {len(rs)} 个安装、{unique:,} 条独立行索引、{int(total["n"].sum()):,} 次查询暴露。分量与总量的最大闭合舍入误差为 {out["closure_max"]:.3g}。','','| 评估组 | 条件 | 位置四分量单轴总体命中率 | 观测总位置单轴 MAE（mm） | 观测总位置向量 RMS（mm） |','|---|---|---:|---:|---:|']
    for p in core:
        if p['budget']=='all' and p['role']!='all' and p['method']==NAMES[1]:
            outl.append(f"| {p['role']} | {p['variant']} | {p['pooled_hit']:.2%} | {p['observed_total_pos_axis_mae']:.5f} | {p['observed_total_pos_vector_rms']:.5f} |")
    if inter:
        outl+=['','单来源关闭后，自身响应残差为零表示模型完全预测了该来源的真实变化，为一对应预测无变化的自身误差。其余来源残差按各自的真实耦合扣除，再按被干预来源的真值幅度归一化。','','| 来源 | 自身响应残差比 | 其余来源残差比 | 方向增益 |','|---|---:|---:|---:|']
        for k in inter:
            if k['role']=='all' and k['method']==NAMES[1]:outl.append(f"| {k['source']} | {k['own']:.4f} | {k['others']:.4f} | {k['gain']:.4f} |")
    outl+=['','逐型号、支持记录数、字段可见性、各项各轴结果见 axis_accuracy.csv。总量和姿态角结果见 total_accuracy.csv，干预响应矩阵误差及串扰见 source_response.csv。逐安装原始累计量、逐折分量变化及支持/查询索引哈希在 cells 中。模型对照为本轮 V8 主干与完整几何候选。']
    (root/'RESULTS.md').write_text('\n'.join(outl)+'\n')

