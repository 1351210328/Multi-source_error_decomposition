"""Report the preregistered gate with a geometry/GP total in the unknown-position component."""
import csv, hashlib, json, subprocess
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'diagnostic_scores'
SUFFIX = ('installation', 'joint', 'payload', 'unknown')
AXES = ('X', 'Y', 'Z', 'Rx', 'Ry', 'Rz')

def main():
    subprocess.run(['sha256sum','-c', str(DEST / 'diagnostic_lock.sha256')], check=True)
    episodes = json.loads((DEST / 'native_cells.json').read_bytes())
    real = list(csv.DictReader((DEST / 'real.csv').open()))
    rows = list(csv.DictReader((DEST / 'native.csv').open()))
    total_rows = sum(e['n'] for e in episodes)
    changed = sum(e['changed'] for e in episodes)
    active = [e for e in episodes if e['changed']]
    assert len(episodes)==12*8*6*2 and all(e['changed']==e['n'] for e in active)
    assert all(all(float(x['base_'+m])==float(x['new_'+m]) for m in ('hits','mae','rms')) for x in rows if x['source']!='3' or int(x['axis'])>=3)
    preserved = {x['profile']:sum(e['changed']>0 for e in episodes if e['profile']==x['profile']) for x in episodes}
    score = np.sum([e['sums'] for e in episodes], axis=0)
    total_mae=np.array([e['obs_mae'] for e in episodes]).sum(0)/(total_rows*3)
    exact=[x for x in rows if x['model']=='all' and x['budget']!='all']
    degraded={m:sum((float(x['new_'+m]) < float(x['base_'+m]) if m=='hits' else float(x['new_'+m]) > float(x['base_'+m])) for x in exact) for m in ('hits','mae','rms')}
    pooled=score[:, :, :3, 0].sum((1,2))/(total_rows*12)
    local=score[:,3,:3,0].sum(1)/(total_rows*3)
    lines=['# 几何与高斯过程总预测诊断','',
      '冻结发布模型与几何专家参数。现有 mix.eligible 判据成立时，将预测总位置改为几何专家的总位置，将差值全部加到未知位置场。其余情况直接返回原预测。几何专家本身使用支持记录拟合总量，支持内姿态组交叉验证以总位置误差作为选择指标；其训练与推理均不直接约束四项来源。',
      '',f'有真值独立局部测试覆盖12个安装、8种掩码、6档支持预算（8、16、32、64、128、256）和2个互换支持/查询折，共{len(episodes):,}个组合。{len(active):,}个组合实际改变预测，覆盖{changed:,}/{total_rows:,}个查询实例。预算和掩码复用查询时重复计入。每条查询断言三项机械来源、全部姿态输出逐值相同，最大闭合残差为{max(e["closure"] for e in episodes):.3g}。','',
      '各掩码的实际启用组合数（每种144个）：'+', '.join(f'{p} {v}' for p,v in sorted(preserved.items())), '',
      f'总位置MAE：{total_mae[0]:.6f} → {total_mae[1]:.6f} mm。四源位置单轴达标率：{pooled[0]:.3%} → {pooled[1]:.3%}；未知位置单轴达标率：{local[0]:.3%} → {local[1]:.3%}。',
      f'在8掩码×6档×4来源×6坐标的{len(exact):,}个比较格中，命中数下降{degraded["hits"]}格，MAE增大{degraded["mae"]}格，RMS增大{degraded["rms"]}格。每项均按零退化检查。', '',
      '| 来源 | 坐标 | 达标率（基线→专家） | MAE（基线→专家） | RMS（基线→专家） |','|---|---|---:|---:|---:|']
    for src,name in enumerate(SUFFIX):
        for axis,ax in enumerate(AXES):
            hits,mae,sqs = (score[:,:,axis,:][:,src,:]/total_rows).T
            lines.append(f'| {name} | {ax} | {hits[0]:.3%} → {hits[1]:.3%} | {mae[0]:.6f} → {mae[1]:.6f} | {sqs[0]**.5:.6f} → {sqs[1]**.5:.6f} |')
    lines+=['','位置坐标单位mm、容差±0.158004 mm。姿态旋转向量单位度、容差±0.003593876849°。',
            '','## 真实固定工位总位置MAE（mm）','','相同工位的相同支持档和五个种子，KR300为已知载荷。实测数据可用于核查总量，无法核查未知位置场或任一物理来源分配。','',
            '| 工位 | 8 | 16 | 32 | 64 |','|---|---:|---:|---:|---:|']
    for arm in ['UR5','R2700','R3100','R3330','W1','W2']:
        table=sorted((x for x in real if x['arm']==arm and x['mode'] in ('local','local_known')),key=lambda x:int(x['budget']))
        lines.append('| '+arm+' | '+' | '.join(f'{float(x["base"]):.5f} → {float(x["new"]):.5f}' for x in table)+' |')
    lines+=['','该诊断仅解释改善总量可能带来的分量代价。原发布版代码与权重保持冻结。']
    (DEST/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    files={f:hashlib.sha256((DEST/f).read_bytes()).hexdigest() for f in ('native.csv','native_cells.json','real.csv','real_cells.json','RESULTS.md','diagnostic_lock.sha256')}
    data=dict(native_installations=12,episodes=len(episodes),activated=len(active),query_instances=total_rows,changed_query_instances=changed,profiles=preserved,pooled_source_hit=pooled.tolist(),unknown_hit=local.tolist(),total_mae=total_mae.tolist(),grid_counts=degraded,cells=len(exact),files=files)
    (DEST/'COMPLETE.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(data,indent=2))

if __name__=='__main__':
    main()
