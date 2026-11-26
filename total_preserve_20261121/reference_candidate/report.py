"""Independent criterion and activity accounting for locked reference challenge."""
import json,csv,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
H=Path(__file__).resolve().parent;P=H.parents[1]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    for line in (H/'frozen.sha256').read_text().splitlines():
        sig,name=line.split(maxsplit=1)
        assert sig==sha(H/name)
    cases=read(H/'challenge_scores.json')
    a={tuple(v[k] for k in ('role','regime','profile','budget','version')):v for v in cases}
    gate={}
    for role in ('development','test'):
        for regime in ('command_only','common_mode'):
            denied=[];checked=0
            for row in cases:
                if (row['role'],row['regime'],row['version'])!=(role,regime,'baseline'):continue
                t=a[role,regime,row['profile'],row['budget'],'reference']
                for m,direction in [('source_hits',1),('source_mae',-1),('source_rms',-1)]:
                    x,y=np.array(row[m]),np.array(t[m])
                    assert np.array_equal(x[:3],y[:3]) and np.array_equal(x[:,3:],y[:,3:])
                    checked+=x.size
                    for src,ax in zip(*np.where(direction*(y-x)<-1e-12)):
                        denied.append(dict(profile=row['profile'],budget=row['budget'],metric=m,source=int(src),axis=int(ax),baseline=float(x[src,ax]),candidate=float(y[src,ax])))
            gate[role+'_'+regime]={'passed':len(denied)==0,'checks':checked,'failed':len(denied),'failures':denied}
    (H/'strict.json').write_text(json.dumps(gate,indent=2)+'\n')
    proof=read(H/'original_proof.json')['unmodified_geometry']
    num_original=sum(v['public_episodes'] for v in proof['summary'].values())
    assert sum(v['episodes_with_nonzero_gate_input'] for v in proof['summary'].values())==0
    docs=['# 名义TCP参考偏差修正备用策略','',
        '原冻结总预测先拟合，校验支持记录中控制器提供的标称位置，和根据CAD算出的末端几何及名义姿态，能否通过共同的常量平移和固定工具偏置解释。正则化死区为臂展的百万分之五。超出死区时，用姿态隔离的四折支持交叉验证逐轴拟合截断到[0,1]的L1斜率；总量变化全部分给未知位置场。机械三分量及全部姿态严格冻结。','',
        f'主数据、原干预/换场面板、M800及新生成的24个本地工位共 {num_original:,} 个公开支持查询组合中，全部直接返回基线对象。','',
        '## 原生姿态配对参考偏差挑战','',
        '固定训练权重、六个预设支持档位、六种掩码和分区。本试验篡改模拟的读数渠道：在世界坐标系中，记录的名义TCP出现与位置相关的固定对称尺度/剪切和光滑偏差，各安装独立定标到0.25–1.50 mm空间变化RMS。机械链、实际物理状态和真实关节不变。若只修改命令坐标，误差定义为实测减命令，真实未知场变成旧未知场减去该偏差；若两者发生同样变化，误差真值保持原值。第二种为阴性对照。该试验检验这一人为约定、难以据真实总量辨别的渠道差异。','',
        '| 分区/偏差渠道 | 模型 | 总位置MAE mm | 总位置RMS mm | 全来源单轴命中 | 未知场单轴命中 | 未知场单轴MAE mm | 未知场向量RMS mm |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in cases:
        if r['profile']!='all' or r['budget']!='all':continue
        docs.append(f"| {r['role']} / {r['regime']} | {r['version']} | {r['total_xyz_mae']:.6f} | {r['total_xyz_rms']:.6f} | {r['pooled_xyz_hit']:.3%} | {np.mean(r['source_hits'][3][:3]):.3%} | {np.mean(r['source_mae'][3][:3]):.6f} | {np.linalg.norm(r['source_rms'][3][:3]):.6f} |")
    docs+=['','## 严格逐来源逐轴零退化检查','']
    for key,d in gate.items():docs.append(f"- {key}，命中、MAE、轴RMS共 {d['checks']} 个比较，{d['failed']} 个退化。")
    docs+=['','## 真实固定工位总位置MAE（mm）','','每处每档采用相同的五个支持抽样。公开KR300使用同区、已知载荷条件。','','| 现场 | 8 | 16 | 32 | 64 |','|---|---:|---:|---:|---:|']
    real=defaultdict(list)
    with (H/'real_scores.csv').open() as f:
        for r in csv.DictReader(f):real[r['arm']].append(r)
    for name,data in real.items():docs.append('| '+name+' | '+' | '.join(f"{float(z['reference_mm']):.5f}" for z in sorted(data,key=lambda z:int(z['budget'])))+' |')
    docs+=['','原始逐场景统计与偏差强度来自 cases/。challenge_scores.json 中每个记录包括四来源×六坐标的命中率、MAE和RMS。逐轴逐档退化记录在 strict.json。所有6处真实工位的原始预测可在 real/ 复查。']
    (H/'RESULTS.md').write_text('\n'.join(docs)+'\n')
    files=['frozen.sha256','original_proof.json','original_cases.csv','strict.json','challenge_scores.json','challenge_summary.csv','real_scores.csv','real_cases.json','RESULTS.md','report.py']
    cases_sha={p.name:sha(p) for p in (H/'cases').glob('*.npz')};assert len(cases_sha)==24
    real_sha={p.name:sha(p) for p in (H/'real').glob('*.npz')};assert len(real_sha)==120
    (H/'COMPLETE.json').write_text(json.dumps({'files':{p:sha(H/p) for p in files},'source_challenge':cases_sha,'measured':real_sha,'sources_passed_for_every_challenge':all(x['passed'] for x in gate.values())},indent=2)+'\n')
if __name__=='__main__':main()

