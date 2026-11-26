"""Make the final all-development comparison; fail when an expected method/budget is missing."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from real_data import BASE,ROBOTS,BUDGETS,SEEDS
from interim_report import compare,modelref,baseline
def write_csv(path,rows):
    with path.open('w',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def execute(out,names):
    e=BASE.parent;ready={}
    for name in names:
        std=e/'v003'/'runs'/f'{name}_dev';ad=e/'v003'/'runs'/f'{name}_adaptation'
        if not ((std/'summary.json').is_file() and (ad/'finished.json').is_file()):raise RuntimeError(f'{name} incomplete')
        ready[(name,'frozen')]=std
        for mode in ('scratch_conditional','virtual_finetuned'):ready[(name,mode)]=ad/mode
    out.mkdir(parents=True)
    lines=['# v006 实机开发对照与复现入口','','同一组机器人、支持姿态、支持预算、开发查询与坐标。各轴绝对残差及三轴算术平均以 mm 计。首篇的统计口径证据、模型初始化与历史划分差异见 `evaluation/v006/protocol_addendum.md`。','','| 运行与策略 | UR5 | R2700 | R3100 | R3330 |','|---|---:|---:|---:|---:|'];allrows=[]
    refs={'论文原文 Mean 轴均值':[np.mean(v) for v in [[.1911,.1953,.1735],[.378,.4878,.3279],[.1483,.1104,.1101],[.1412,.1999,.1125]]]}
    for desc,fn in [('同预算GTPN单初始化',baseline),('同支持五初始化集成',modelref(BASE/'runs'/'ensemble_dev')),('固定机理及仿射标定',modelref(e/'v005'/'runs'/'initial_affine_prior'))]:
        refs[desc]=[np.mean([abs(fn(r,s)['pred']-fn(r,s)['truth']).mean() for s in SEEDS]) for r in ROBOTS]
    def display(name,nums):lines.append('| '+name+' | '+' | '.join(f'{x:.5f}' for x in nums)+' |')
    for k,v in refs.items(): display(k,v)
    for (name,mode),d in ready.items():
        m64=[]
        for r in ROBOTS:
            for n in BUDGETS:
                vals=[]
                for s in SEEDS:
                    ds=np.load(d/f'{r}_n{n}_s{s}.npz');diff=ds['pred']-ds['truth'];vals.append(abs(diff).mean())
                    allrows.append({'run':name,'mode':mode,'robot':r,'budget':n,'support_seed':s,'query_records':len(diff),'macro_mae_mm':vals[-1],'x_mae_mm':abs(diff[:,0]).mean(),'y_mae_mm':abs(diff[:,1]).mean(),'z_mae_mm':abs(diff[:,2]).mean(),'vector_rmse_mm':np.sqrt(np.mean(np.sum(diff**2,axis=1))),'p95_norm_mm':np.quantile(np.linalg.norm(diff,axis=1),.95)})
                if n==64:m64.append(np.mean(vals))
        display(name+' '+mode,m64)
    write_csv(out/'all_seeds_budgets.csv',allrows)
    lines+=['','表内为64条支持记录。每个训练/部署办法的8、16、32、64条预算及五种子逐项结果见 `all_seeds_budgets.csv`；固定机理模型的不同量程在下表。','','| 机器人 | 32条 | 48条 | 64条 | 可用支持池 | 支持池50% | 支持池75% | 支持池100% |','|---|---:|---:|---:|---:|---:|---:|---:|']
    curve=json.loads((BASE/'runs'/'physical_budget_curve'/'summary.json').read_text())['robots']
    for r in ROBOTS:
        q=curve[r];v=q['macro_mae_by_budget'];z=q['pool_fractions']
        lines.append('| '+r+' | '+' | '.join(f'{v[str(b)]:.5f}' for b in (32,48,64))+' | '+str(q['pool_records'])+' | '+' | '.join(f"{v[str(z[k])]:.5f} ({z[k]}条)" for k in ('0.5','0.75','1'))+' |')
    infer={}
    for nm in names:
        direct=ready[(nm,'frozen')]
        fns={'gtpn_single':baseline,'gtpn_ensemble':modelref(BASE/'runs'/'ensemble_dev'),'fixed_physical':modelref(e/'v005'/'runs'/'initial_affine_prior')}
        for mode in ('scratch_conditional','virtual_finetuned'): fns[mode]=modelref(ready[nm,mode])
        infer[nm]={k:compare(direct,f) for k,f in fns.items()}
    (out/'paired_comparisons_64.json').write_text(json.dumps(infer,indent=1)+'\n')
    lines+=['','相同支持种子和查询姿态组的成对误差比值、单侧95%上界、绝对差和双侧区间见 `paired_comparisons_64.json`。区间只描述这些历史物理安装实例。','','复现使用服务器 `/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python`。完整命令、依赖版本与冻结方式见 `evaluation/README.md`。训练/部署记录分别在 `evaluation/v003/runs/<run>_dev`、`<run>_adaptation`。从头学习和微调各使用真实支持集内12次交叉分组监督更新；固定权重比较只读取支持观测做前向。真实测试仍封存。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();execute(a.output,a.runs)
