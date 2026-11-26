"""Check V8 role manifests, every training epoch and every formal query exactly once per budget."""
import json
from pathlib import Path
from . import data
from .bridge import BUDGETS

def main():
    t=data.T
    roles={k:data.read(data.role_lock(k)) for k in data.EXPECTED}
    plan=data.plans()
    meta={r['scene_id']:r for r in plan}
    trained={r['scene_id']:r['rows'] for r in (json.loads(l) for l in (data.G/'accepted_train.jsonl').read_text().splitlines())}
    epochs=[]
    for e in range(1,5):
        ledger=data.read(t/'ledger'/f'e{e}_training.json')
        rows=[row for rank in range(ledger['world_processes']) for row in data.read(t/'ledger'/f'e{e}_r{rank}.json')]
        d={s:n for s,n,b,m in rows}
        if len(d)!=len(rows) or d!=trained or ledger['train_rows']!=sum(trained.values()):
            raise ValueError(('Missing/duplicate training rows',e))
        if any(meta[s]['role']!='train' or b not in BUDGETS for s,n,b,m in rows):
            raise ValueError('Invalid training role or budget')
        epochs.append(dict(epoch=e,rows=ledger['train_rows'],installs=ledger['train_scenes'],steps=len(ledger['steps']),mean_loss=ledger['mean_scene_loss'],wall_seconds=ledger['wall_seconds'],checkpoint_sha256=ledger['weights_sha256']))
    release=data.read(t/'release.json')
    rowsum={k:r['rows'] for k,r in roles.items()}
    corpus=data.read(data.G/'audit.json')
    generation={r['scene_id']:r['receipt_sha256'] for r in (json.loads(l) for l in (data.G/'accepted.jsonl').read_text().splitlines())}
    combined={s:v for k,val in roles.items() for s,v in val['receipts'].items()}
    assert len(combined)==4300 and combined==generation
    assert sum(rowsum.values())==corpus['rows'] and corpus['plan_sha256']==data.PLAN_SHA
    if release['checkpoint_sha256']!=data.sha(t/'best.pt') or release['deployed_code']!=data.deployed_digest():
        raise ValueError('Release changed')
    totals={}
    for role in ('development','calibration','test','heldout_model'):
        root=t/'evaluation'/role;report=data.read(root/'results.json')
        if report['unique_queries']!=rowsum[role] or report['all']['n']!=len(BUDGETS)*rowsum[role]:
            raise ValueError(('Incomplete scored queries',role))
        if report['all']['trials']!=12*report['all']['n']:
            raise ValueError('Incorrect source/axis denominator')
        if set(report['by_budget'])!=set(map(str,BUDGETS)) or any(v!=2*roles[role]['installs'] for v in report['actual_forward_episodes_by_budget'].values()):
            raise ValueError('Missing actual deployed forward on either pose fold')
        totals[role]=dict(installs=report['installations'],models=report['robot_models'],unique_rows=rowsum[role],query_exposures=report['all']['n'],deployed_hit=report['all']['deployed_source_position_axis_hit'],total_vec_rms_mm=report['all']['observed_total_vector_rms'][0],total_axis_mae_mm=report['all']['total_axis_mae'][1][:3],max_closure=report['max_closure'],geometric_changed_queries=sum(report['geometric_changes_by_budget'].values()),sha256=data.sha(root/'results.json'))
    out=dict(stage='V8 full synthetic training and source-labelled evaluation',row_coverage=rowsum,accepted_rows=sum(rowsum.values()),release_epoch=release['epoch'],new_checkpoint=release['checkpoint_sha256'],full_audit_sha256=data.sha(data.G/'audit.json'),all_accepted_sha256=data.sha(data.G/'accepted.jsonl'),prior_fit_rows=len(trained),training_epochs=epochs,roles=totals,geometry_sha=release['deployed_code'])
    # The empirical prior is one installation-level contribution per training scene.
    out['prior_training_installations']=out.pop('prior_fit_rows')
    docs=['# V8 训练与仿真验证结果','','V8在本次新生成的43种六轴机械臂4300个安装上训练和评测。37个型号用于训练与同型号安装划分，另6个型号的100个安装/型号全部留出。神经网络随机初始化，各项数据先验只从2590个新训练安装估计。支持与查询姿态分组互斥，每个训练轮次的每一条训练记录恰好作为查询一次。','','| 轮次 | 训练安装 | 唯一查询 | AdamW步数 | 平均场景损失 |','|---:|---:|---:|---:|---:|']
    for r in epochs:docs.append(f"| {r['epoch']} | {r['installs']} | {r['rows']} | {r['steps']} | {r['mean_loss']:.6f} |")
    docs+=['',f"开发集32/128条支持的四源单轴命中率决定冻结轮次，本次选中第{release['epoch']}轮。随后在六个固定支持数8/16/32/64/128/256下测试，每个预算覆盖各分区全部记录。所有查询实际调用已冻结的 V8.geometry_addback.candidate.forward。",'','| 分区 | 安装 | 型号 | 不重复记录 | 六档查询次数 | 四来源位置单轴达标率 | 对实测总向量RMS(mm) | 几何分支修正查询数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for role,r in totals.items():docs.append(f"| {role} | {r['installs']} | {r['models']} | {r['unique_rows']} | {r['query_exposures']} | {r['deployed_hit']:.5%} | {r['total_vec_rms_mm']:.6f} | {r['geometric_changed_queries']} |")
    docs+=['','位置达标指四个来源、X/Y/Z单轴绝对误差≤0.158004 mm。逐预算、输入缺失方式、型号的结果位于 evaluation/<分区>/results.json，位置/姿态、来源和XYZ统计分别记录。权重、代码与分区的校验值在 release.json、data_lock.json 和 locks/。']
    (t/'RESULTS.md').write_text('\n'.join(docs)+'\n')
    out['report_sha256']=data.sha(t/'RESULTS.md')
    data.save(t/'COMPLETE.json',out)
    print(json.dumps(out,ensure_ascii=False),flush=True)
if __name__=='__main__':
    main()
