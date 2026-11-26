"""Cross the three training initializations with identical strict development installations and support draws."""
from pathlib import Path
import hashlib
import json
import numpy as np
from compare_versions import metrics, summarize

HERE = Path(__file__).resolve().parent
SEEDS = (17, 29, 41)
N_BOOT = 5000

def build():
    panels = {}
    signatures = {}
    digests = {}
    for seed in SEEDS:
        source = HERE/'runs'/f'strict_growth_1200_v012_s{seed}_paired'
        _, rows, _, _ = summarize(source)
        panel = {(r['poses'],r['mode'],r['scene'],r['seed']):r for r in rows}
        observed = {k:(x['support_sha256'],x['query_sha256']) for k,x in panel.items()}
        if signatures and signatures != observed:
            raise RuntimeError('Episode identity differs between training seeds')
        signatures = observed
        panels[seed] = panel
        digests[str(seed)] = hashlib.sha256((source/'metrics.jsonl').read_bytes()).hexdigest()
    conditions = sorted({k[:2] for k in signatures})
    result = {}
    for poses,mode in conditions:
        keys = [k for k in signatures if k[:2] == (poses,mode)]
        scenes = sorted({k[2] for k in keys})
        samples = sorted({k[3] for k in keys})
        metrics_by_cell = {
            (s,i,j):metrics(panels[s][poses,mode,i,j]) for s in SEEDS for i in scenes for j in samples
        }
        rng = np.random.default_rng(61427)
        # All seeds use the same installation and support draws within a bootstrap replicate.
        train = rng.integers(len(SEEDS),size=(N_BOOT,len(SEEDS)))
        sites = rng.integers(len(scenes),size=(N_BOOT,len(scenes)))
        support = rng.integers(len(samples),size=(N_BOOT,len(scenes),len(samples)))
        fields = {}
        for measure in next(iter(metrics_by_cell.values())):
            lattice = np.array([[[metrics_by_cell[s,i,j][measure] for j in samples] for i in scenes] for s in SEEDS])
            draw = lattice[train[:,:,None,None],sites[:,None,:,None],support[:,None,:,:]].mean((1,2,3))
            fields[measure] = dict(mean=float(lattice.mean()),ci95=np.quantile(draw,[.025,.975]).tolist(),
                                   by_training_init=dict(zip(map(str,SEEDS),lattice.mean((1,2)).tolist())))
        result[f'{poses}_{mode}'] = fields
    out = dict(development_only=True,episodes_per_checkpoint=len(signatures),training_seeds=SEEDS,
               metrics_sha256=digests,bootstrap_repetitions=N_BOOT,
               scope='Unseen simulated installations, conditional on the 1200-stage training corpus. Aggregate task-vector RMSE, not pooled-row RMSE.',
               results=result)
    target=HERE/'runs/strict_growth_1200_v012_paired_aggregate'
    target.mkdir(exist_ok=True)
    (target/'summary.json').write_text(json.dumps(out,indent=1)+'\n')
    lines=['# 三次训练的逐来源严格虚拟开发结果','',
           '三次虚拟训练的随机种子为17、29、41。每种可见条件包含12个开发安装实例，每实例抽两份支持集，64条支持、32条查询。支持与查询的指纹跨训练种子相同。下表按训练、安装、支持等权汇总每任务的向量RMSE，位置单位mm，姿态单位度。','',
           '| 支持姿态／条件 | 安装 | 关节 | 负载 | 未知 | 总位置 | 总姿态 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for condition, fields in result.items():
        values=[fields[m]['mean'] for m in ('installation_pos_mm','joint_pos_mm','payload_pos_mm','unknown_pos_mm','total_pos_mm','total_attitude_deg')]
        lines.append('| '+condition+' | '+' | '.join(f'{x:.4f}' for x in values)+' |')
    lines+=['','summary.json 提供每个指标的分种子结果和交叉重抽95%区间，同时列出四项旋转向量RMSE与隐藏质量内部估计误差。']
    (target/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    build()
