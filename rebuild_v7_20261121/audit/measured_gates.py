"""Pair the rebuilt model with the first-paper baseline on identical held-out real rows."""
import json
import sys
from pathlib import Path

import numpy as np

D=Path(__file__).resolve().parents[1]
P=D.parent
sys.path.insert(0,str(P/'experiments/full_coverage_v2/evaluation'))
from common import paired_bootstrap

def main():
    orig=P/'experiments/marginal_hits_v7/real_validation/internal/run_20261120_world'
    old=json.loads((orig/'results.json').read_bytes())
    metrics={}
    for arm in ('UR5','R2700','R3100','R3330'):
        new=[];ref=[];group=None
        for seed in (17,29,41,53,67):
            name=f'{arm}_n64_s{seed}.npz'
            with np.load(orig/'cells'/name) as before,np.load(D/'training/real/four'/name) as after:
                for idx in ('support','query'):
                    assert np.array_equal(before[idx],after[idx])
                np.testing.assert_allclose(after['truth'],before['truth'],rtol=0,atol=1e-10)
                new.append(after['total'][:,:3]-after['truth'])
                ref.append(before['gtpn']-before['truth'])
                if group is not None:assert np.array_equal(group,before['group'])
                group=before['group']
        v=paired_bootstrap(new,ref,group)
        tol=old['comparisons64'][arm]['historical_marker']
        metrics[arm]={'GTPN':v,'paired_pass':v['ratio_upper95']<=1.10,'upper_limit_for_ratio':1.10,
                      'first_paper_absolute_marker_mm':tol,'point_pass':v['candidate_macro_mae_mm']<=tol}
    out=D/'audit/measured_gates.json'
    out.write_text(json.dumps(metrics,indent=2)+'\n')
    lines=['# 64 条支持测量的四台实机门限','',
        '每台沿用同一工作区、相同查询姿态和五次支持抽取。配对重采样覆盖支持抽取及查询姿态组，给出模型与同划分重建 GTPN 的轴向 MAE 比值单侧95%上界。比较同时保留首篇论文历史均值的110%绝对门限。','',
        '| 机器人 | 重构 MAE (mm) | 同划分 GTPN MAE (mm) | 比值上界 | 上界 ≤1.10 | 历史绝对门限 (mm) | 满足绝对门限 |','|---|---:|---:|---:|---|---:|---|']
    for arm,d in metrics.items():
        a=d['GTPN']
        lines.append(f"| {arm} | {a['candidate_macro_mae_mm']:.5f} | {a['reference_macro_mae_mm']:.5f} | {a['ratio_upper95']:.3f} | {'是' if d['paired_pass'] else '否'} | {d['first_paper_absolute_marker_mm']:.5f} | {'是' if d['point_pass'] else '否'} |")
    (D/'audit/MEASURED_GATES.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()

