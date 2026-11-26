"""Measure changes in inferred mechanical allocations on historical real development queries after site fitting."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'evaluation/v003')]
from inference.predict import FrozenScenePredictor
from real_data import ROBOTS,SEEDS,BUDGETS,read_records,frozen_manifest,task_input

RUN='strict_growth_1200_v012_s41'
SOURCES=('installation','joint','payload','unknown')

def main():
    torch.set_num_threads(2)
    folder=ROOT/'runs'/RUN
    network=FrozenScenePredictor(folder/'best.pt').model
    data=read_records(); manifest=frozen_manifest()
    measurement=ROOT/'evaluation/v003/runs'
    adap=measurement/(RUN+'_adaptation')
    frozen=measurement/(RUN+'_dev')
    if not (adap/'finished.json').is_file():
        raise RuntimeError('Site fits are incomplete')
    report=ROOT/'evaluation/reports/e3_v012'
    outputs=report/'component_predictions'
    outputs.mkdir(exist_ok=True)
    cells=[]
    with torch.inference_mode():
        for robot in ROBOTS:
            cfg=manifest[robot]; query=cfg['partitions']['development']
            for n in BUDGETS:
                for seed in SEEDS:
                    name=f'{robot}_n{n}_s{seed}'; support=cfg['support_order'][str(seed)][:n]
                    u=task_input(robot,support,query,data[robot])
                    with np.load(frozen/(name+'.npz')) as ref:
                        assert list(ref['ids'])==query
                        base_parts=ref['parts'].copy()
                        base_total=ref['total'].copy()
                    bundle={'query':query,'support':support,'frozen_parts':base_parts,'frozen_total':base_total}
                    for mode in ('scratch_conditional','virtual_finetuned'):
                        stage=adap/mode/name;log=json.loads((stage/'training.json').read_text())
                        assert log['outer_support_ids']==support and len(log['loss_and_gradient'])==12
                        state=torch.load(stage/'weights.pt',weights_only=True,map_location='cpu')
                        network.load_state_dict(state); network.eval()
                        pred=network(u); parts=pred['parts'].numpy();total=pred['total'].numpy()
                        np.testing.assert_allclose(parts.sum(1),total,atol=6e-6,rtol=1e-5)
                        with np.load(adap/mode/(name+'.npz')) as old:
                            assert list(old['ids'])==query
                            np.testing.assert_array_equal(total[:,:3],old['pred'])
                        dp=parts-base_parts
                        x={'robot':robot,'budget':n,'seed':seed,'mode':mode,'n_queries':len(query)}
                        for j,source in enumerate(SOURCES):
                            x[source]={'mean_position_change_norm_mm':float(np.linalg.norm(dp[:,j,:3],axis=1).mean()),
                                       'mean_rotvec_change_norm_deg':float(np.linalg.norm(dp[:,j,3:],axis=1).mean())}
                        x['total_mean_position_change_norm_mm']=float(np.linalg.norm(total[:,:3]-base_total[:,:3],axis=1).mean())
                        cells.append(x)
                        bundle[mode+'_parts']=parts;bundle[mode+'_total']=total
                    np.savez_compressed(outputs/(name+'.npz'),**bundle)
    metrics={};keys=['mean_position_change_norm_mm','mean_rotvec_change_norm_deg']
    for robot in ROBOTS:
        metrics[robot]={}
        for n in BUDGETS:
            metrics[robot][str(n)]={}
            for mode in ('scratch_conditional','virtual_finetuned'):
                rows=[r for r in cells if (r['robot'],r['budget'],r['mode'])==(robot,n,mode)]
                metrics[robot][str(n)][mode]={s:{k:float(np.mean([r[s][k] for r in rows])) for k in keys} for s in SOURCES}
    note='The old four robot datasets provide only measured total XYZ error. Changes in source estimates are output shifts in the base frame; they cannot establish better or worse source recovery or physical parameter accuracy.'
    payload=dict(split='development',run=RUN,physical_label_boundary=note,per_condition=metrics,cells=cells,
                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (report/'component_shifts.json').write_text(json.dumps(payload,indent=1)+'\n')
    f=report/'README.md';text=f.read_text().replace('# v006 实机开发对照与复现入口','# v012 实机开发对照与复现入口')
    title='## 微调引起的逐来源变化'
    first=text.split(title)[0].rstrip()
    details=[title,'','三种策略共享同一架构和相同支持/查询。固定模型执行前向；随机初始化和虚拟预训练初始化各用现场支持集完成12步AdamW，学习率0.0001。每步留出约四分之一的支持姿态作为内部监督，仅优化总XYZ的Smooth L1损失，beta为0.25 mm。现场更新按既定E3方案开放全部神经参数，包括虚拟预训练时冻结的机理直接预测分支。','','下表给出64条现场支持条件下，微调相对冻结前向的各项位置贡献变化。每项计算同一查询上的新旧贡献向量差的长度，再对查询和5份支持均值，单位mm。旧实机只实测了总XYZ，各项变化只能证明分配发生移动。基座系纯安装项的直接贡献为零。','','| 机型 | 安装 | 关节 | 负载 | 未知 |','|---|---:|---:|---:|---:|']
    for r in ROBOTS:
        d=metrics[r]['64']['virtual_finetuned']
        details.append('| '+r+' | '+' | '.join(f"{d[s][keys[0]]:.6f}" for s in SOURCES)+' |')
    details+=['','每个预算和随机种子的逐来源位置／角度变化见 component_shifts.json，逐次查询预测保存在 component_predictions。现场记录没有独立末端姿态或来源真值。']
    f.write_text(first+'\n\n'+'\n'.join(details)+'\n')
if __name__=='__main__':
    main()
