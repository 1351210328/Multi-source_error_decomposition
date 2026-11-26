"""Compare estimated and native changes across output labels after a one-source switch."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = ['安装平移', '等效关节零偏', '负载响应', '未知位置场']
METRICS = ['changed_output_error_ratio', 'whole_matrix_error_ratio', 'other_output_error_ratio',
           'changed_output_gain', 'predicted_share_changed_output', 'native_share_changed_output']
EPS = 1e-18


def scores(cells, switched):
    p, t, err, dot = np.moveaxis(cells, -1, 0)
    rest = [i for i in range(4) if i != switched]
    true_power = t[..., switched]
    def div(top, bottom):
        return np.divide(top, bottom, out=np.full_like(top, np.nan, dtype=float), where=bottom > EPS)
    return np.stack((np.sqrt(div(err[..., switched], true_power)),
                     np.sqrt(div(err.sum(-1), t.sum(-1))),
                     np.sqrt(div(err[..., rest].sum(-1), true_power)),
                     div(dot[..., switched], true_power),
                     div(p[..., switched], p.sum(-1)),
                     div(t[..., switched], t.sum(-1))), -1)


def main():
    design = json.loads((HERE / 'panel_design.json').read_text())
    records = []
    for scene in design['scene_ids']:
        with np.load(HERE / 'cells' / (scene + '.npz'), allow_pickle=False) as file:
            # position-only, all six budgets, XYZ interference matrix
            records.append((str(file['role']), str(file['model']), file['effect'][:, 0, :, :, 0, :].sum(axis=0)))
    rng = np.random.default_rng(20261121)
    rows = []
    for group in ('test', 'heldout_model'):
        subset = [r for r in records if r[0] == group]
        models = sorted({r[1] for r in subset})
        block = np.stack([np.stack([r[2] for r in subset if r[1] == m]) for m in models])
        n, installs = block.shape[:2]
        # First resample robot models, then their installations, never individual axes or rows.
        select = rng.integers(n, size=(2000, n))
        pick = rng.integers(installs, size=(2000, n, installs))
        boot = block[select[:, :, None], pick].sum((1, 2))
        for source, name in enumerate(SOURCES):
            point = scores(block.sum((0, 1))[source], source)
            conf = np.nanquantile(scores(boot[:, source], source), [.025, .975], axis=0)
            for j, metric in enumerate(METRICS):
                rows.append(dict(group=group, source=name, metric=metric, estimate=point[j],
                                 lower95=conf[0,j], upper95=conf[1,j], robot_models=n, installs=n*installs))
    target = HERE / 'attribution_checks.csv'
    with target.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    note = """# 单来源配对变化的判读

同一安装分别关闭四种来源之一，再向冻结模型提供相同的指令和同一组支持姿态的对应测量。主表使用最少现场信息的条件，汇总 8、16、32、64、128、256 条支持记录对应的查询。关闭关节或柔顺性也可能改变另一项的 Shapley 真值；每个单元格均对照原生反事实重算的变化。

* changed_output_error_ratio 表示受干预来源自身响应的三维预测残差 RMS 除以真实响应 RMS。完全没有响应的参照值是 1，完全正确的参照值是 0。
* whole_matrix_error_ratio 同时纳入四个输出。即使来源间有真实耦合，该指标也会针对各自的真实变化计分。
* other_output_error_ratio 只累计其余三个输出中偏离各自真实变化的部分，以受干预来源的真实响应 RMS 为单位。
* changed_output_gain 是预测对真实响应方向的投影增益，1 为幅度匹配，负值表示总体方向相反。
* predicted_share_changed_output 和 native_share_changed_output 分别描述预测、物理参考在受干预输出上的响应平方量占比。占比高时仍需查看幅度和其它输出偏差。

区间采用按机器人型号、再按安装的两层自助抽样。留出组有六款机器人，每款只在配对面板中取两个安装，区间应结合正式的 600 安装型号留出结果解读。每次调换函数都保持该安装的噪声抽样相同，因此检验的是系统性来源变化。
"""
    (HERE / 'ATTRIBUTION.md').write_text(note, encoding='utf-8')
    names = ['attribution_check.py', 'attribution_checks.csv', 'ATTRIBUTION.md']
    (HERE / 'attribution_receipt.json').write_text(json.dumps({n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}, indent=2)+'\n')


if __name__ == '__main__':
    main()

