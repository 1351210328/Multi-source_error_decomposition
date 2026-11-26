"""Best possible separable predictions when different loads have identical public query inputs."""
import csv
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
G = H.parent / 'generation'
TOL = 0.158004
NAMES = ('安装平移', '等效关节零偏', '负载响应', '未知位置场')

def scene_bounds(labels, repeats):
    # Poses x masses x sources x axes. Every mass within a given pose has the same number of repeats.
    p, m, s, _ = labels.shape
    weights = repeats[:, None, None, None]
    same = labels.mean(axis=1, keepdims=True)
    err_square = ((labels - same) ** 2 * weights).sum((0, 1, 3))
    total = labels.sum(axis=2)
    total_square = ((total-total.mean(axis=1,keepdims=True))**2 * repeats[:,None,None]).sum()
    ordered=np.sort(labels, axis=1)
    best=np.zeros((p,s,3),dtype=int)
    for start in range(m):
        # One output may hit all values in a closed interval of width 2*tol.
        span=ordered[:,start:]-ordered[:,start,None]
        best=np.maximum(best, (span <= 2*TOL + 1e-12).sum(axis=1))
    max_hits=(best*repeats[:,None,None]).sum((0,2))
    return err_square,total_square,max_hits,int(m*repeats.sum())

def main():
    panel=json.loads((H/'panel_design.json').read_bytes())
    chosen=set(panel['scene_ids'])
    spec=[json.loads(x) for x in (G/'plan.jsonl').read_text().splitlines()]
    specs=[r for r in spec if r['scene_id'] in chosen]
    assert len(specs)==86 and (H/'receipt.json').is_file()
    grouped={}
    for rec in specs:
        sid=rec['scene_id']
        with np.load(G/'arrays'/(sid+'.npz')) as z:
            val=scene_bounds(z['source_position_mm'],z['repeats'])
        with np.load(H/'cells'/(sid+'.npz')) as scored:
            # Same query records evaluated at six budgets; an identical support set is shared across loads at a pose.
            pi=panel['profiles'].index('position_only')
            observed=(scored['hits'][:,pi,0].sum((0,2)), scored['sse'][:,pi,0,:,0].sum(0))
        group=grouped.setdefault(rec['role'],[]);group.append((val,observed))
    out=[]
    for name,scenes in grouped.items():
        sums,sums_total,ceil,n=tuple(sum(v[i] for v,o in scenes) for i in range(4))
        hits=sum(o[0] for v,o in scenes);ss=sum(o[1] for v,o in scenes)
        for i,src in enumerate(NAMES):
            upper=ceil[i]/(3*n);actual=hits[i]/(3*n*6)
            floor=np.sqrt(sums[i]/n);actual_rmse=np.sqrt(ss[i]/(6*n))
            if actual>upper+1e-9 or actual_rmse+1e-8<floor:
                raise ValueError((name,src,'different public input or model leakage',float(actual),float(upper),float(actual_rmse),float(floor)))
            out.append(dict(split=name,source=src,query_n=n,attainable_hit_upper_bound=upper,
                            model_hit_rate=actual,minimum_vector_rms_mm=floor,model_vector_rms_mm=actual_rmse,
                            total_minimum_vector_rms_mm=np.sqrt(sums_total/n)))
    with (H/'missing_load_bounds.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=out[0].keys());wr.writeheader();wr.writerows(out)
    lines=['# 负载信息完全缺失时的可区分性','',
        '在仅给关节指令和名义位姿、支持实测位置的评测档，同一安装的同一目标姿态在五种质量下具有相同的公开查询输入。对同一支持集，确定性模型只能输出一个值。利用模拟真值可以给出两条可核查的界限。给每个目标姿态都使用其五种质量的真值均值，可得均方误差的理论最低值。对每个来源和坐标轴在真值中寻找跨度不超过 2×0.158004 mm 的最大子集，可得该轴命中数的最高可能值。两条界分别计算，允许使用查询真值的理想估计器才可能达到；上界与下界无需由同一预测同时实现。','',
        '下表取已登记的86个安装，所有支持预算，常规未知场；每个估计均使用成对面板中完全相同的安装和查询。单位为毫米，命中率以所有位置轴统计。','',
        '| 机器人组 | 来源 | 理论最高命中率 | 模型命中率 | 最低可能三维 RMS | 模型三维 RMS |','|---|---|---:|---:|---:|---:|']
    for r in out:
        lines.append(f"| {'熟悉型号' if r['split']=='test' else '未见型号'} | {r['source']} | {r['attainable_hit_upper_bound']:.2%} | {r['model_hit_rate']:.2%} | {r['minimum_vector_rms_mm']:.4f} | {r['model_vector_rms_mm']:.4f} |")
    (H/'MISSING_LOAD.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()

