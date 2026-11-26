"""Finalize after native generation, training, formal test suites and independent public-API replay."""
import csv,hashlib,json,os,sys,time
from pathlib import Path
from .package_source import main as package_source,sha
from .portable import validate
from .special_summary import build
from .evidence import collect
from .source_rates import rows as source_rows
H=Path(__file__).resolve().parents[1]
def read(p):return json.loads((H/p).read_bytes())
def atomic(path,txt):
    tmp=path.with_suffix('.tmp');tmp.write_text(txt,encoding='utf-8');os.replace(tmp,path)
def run():
    gen=read('generation/COMPLETE.json');training=read('training/COMPLETE.json');lock=read('training/release.json')
    panel={k:read(k+'/COMPLETE.json') for k in ('studies','external_m800','challenges')}
    real=read('real/results/COMPLETE.json');gat=read('benchmarks/RESULTS.json');native=read('generation/native_validation_summary.json')
    assert real['real_same_workspace_cases']==240 and real['primary_cells']==24
    assert gen['physical_records']==training['accepted_rows'] and training['new_checkpoint']==real['checkpoint']==sha(H/'training/best.pt')==lock['checkpoint_sha256']
    assert gen['installations']==4300 and gen['models']==43 and len(training['training_epochs'])==4 and all(e['rows']==gen['roles']['train']['rows'] and e['installs']==2590 for e in training['training_epochs'])
    assert native['full_native_terminal_state_replays']==4300000 and native['collisions_in_exported_conditions']==0
    assert all(int(v['sites'])==n for v,n in zip(panel.values(),(86,6,12)))
    for a,x in panel.items():
        for path,s in x['output_hashes'].items():assert sha(H/a/path)==s,(a,path)
    old=read('archive/port_parity.json');assert old['old_weights']!=training['new_checkpoint'] and old['identical_cases']==240
    with (H/'real/results/by_cell.csv').open(newline='') as f:allrows=list(csv.DictReader(f))
    axes={k:'XYZ'[i] for i,k in enumerate('xyz')};splits=[('train','训练'),('development','开发选权重'),('calibration','校准'),('test','已见型号的新安装测试'),('heldout_model','训练未见的型号测试')]
    headline=f"本轮在服务器 genshin 环境完成 V8。Isaac Sim 重新生成 {gen['installations']:,} 个主安装、{gen['physical_records']:,} 条观测；37 种型号参与网络训练，6 种型号整机留出。网络随机初始化，独立估计新数据先验，全量训练 4 轮，由开发集选中第 {lock['epoch']} 轮。"
    doc=['# V8 从零训练与验证报告','',headline,'','## 从哪里开始训练','',
        '本次保留了重构 V7 的全部主干分支，并加入内部连接的直接几何预测分支。旧权重只放在 archive 中验证代码移植是否一致，未进入正式训练。V8 的直接几何头采用未训练的解析默认值，部署时用本工位的支持记录拟合，第一连接的自由转动列保持为零。常规、专项与实机测试全部使用本轮新权重。','',
        '| 主数据分区 | 机器人型号数 | 安装数 | 不重复观测数 | 四来源位置单轴达标率 | 逐次总位置三维 RMS（mm） |',
        '|---|---:|---:|---:|---:|---:|']
    for k,n in splits:
        rc=gen['roles'][k]
        if k=='train':doc.append(f"| {n} | 37 | {rc['scenes']:,} | {rc['rows']:,} | — | — |")
        else:
            r=training['roles'][k];doc.append(f"| {n} | {r['models']} | {r['installs']:,} | {r['unique_rows']:,} | {100*r['deployed_hit']:.2f}% | {r['total_vec_rms_mm']:.5f} |")
    doc+=['','每条训练观测在每轮都作为查询一次。其余四个分区在 8、16、32、64、128、256 条支持的六种预算下逐一计分，同一姿态的不同负载和重复观测不跨支持与查询。达标指每个位置来源在世界系某一轴上的预测与该来源的条件均值相差不超过 0.158004 mm。实机的三轴 MAE 与仿真的三维向量 RMS 使用不同计算方式。','',
        f"主数据完成 {native['full_native_terminal_state_replays']:,} 次原生姿态与载荷回放，独立核对 {native['independent_counterfactual_switch_states']:,} 个机械组合状态；导出工况碰撞为 {native['collisions_in_exported_conditions']}。训练与其余分区的场景身份分离，生成种子与上次实验分离。",'','## 同工位实机复核','',
        '下表给每个工位 64 条支持，使用五组冻结抽样。四台项目机器按查询求 XYZ 平均绝对误差，公开 KR300 按姿态等权，表内取已知负载条件。真机复核使用项目保存的观测；没有新采集的独立真机数据或实测分来源标签。','',
        '| 工位 | 旧重构 V7 | 上轮冻结权重接回几何分支 | 本轮 V8 主干 | 本轮 V8 完整模型 | 历史项目最优 | 直接分支生效抽样数 / 5 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    names={'UR5':'UR5','R2700':'KR210-R2700-2','R3100':'KR210-R3100','R3330':'KR240-R3330','W1':'KR300 工位 1','W2':'KR300 工位 2'}
    for r in allrows:
        if r['budget']=='64' and r['mode'] in ('local','local_known'):
            doc.append('| {} | {:.5f} | {:.5f} | {:.5f} | {:.5f} | {:.5f} | {} |'.format(names[r['site']],*[float(r[k]) for k in ('V7_rebuild_mae_mm','previous_geometry_mae_mm','V8_backbone_mae_mm','V8_mae_mm','historic_best_mm')],r['active_draws']))
    doc+=['',f"完整复核覆盖 {real['real_same_workspace_cases']} 个同工位条件与抽样组合，前向处理 {real['query_exposures']:,} 次查询，其中 {real['scored_exposures']:,} 次符合各模式的计分条件。原四台同划分 GTPN 相对门限通过 {sum(r['paired_gtpn_pass'] for r in gat.values())}/4 台，第一篇论文历史绝对门限通过 {sum(r['passed_past_absolute'] for r in gat.values())}/4 台。直接分支停用时，输出与本轮同一主干完全一致；从头训练后主干本身可以与旧权重不同。完整 8/16/32/64 对照见 real/results/by_cell.csv。",'','## 专项验证','',
        '| 项目 | 安装数 | 型号数 | 不重复观测数 | 测试内容 |','|---|---:|---:|---:|---|']
    about={'studies':'逐一关闭来源与改变未知场规律；在已见、未见型号上配对','external_m800':'主训练目录外的六轴 FANUC M-800','challenges':'局部支持、理论坐标或理论与实测同偏、内部连接力臂偏差'}
    for k,v in panel.items():doc.append(f"| {k} | {v['sites']} | {v['models']} | {v['unique_observations']:,} | {about[k]} |")
    doc+=['','studies 中的 86 个安装是主测试分区的配对试验子集。M-800 和局部压力测试安装均单独重新生成。直接几何分支一旦启用，其总位置变化归入未知位置项。各来源单轴评分与已实测的退化条件见对应专项报告，指标保全不能从真实总误差单独推断。','',
         '## 文件与复现','',
         f"- 正式权重为 training/best.pt，SHA-256 为 `{training['new_checkpoint']}`。模型选定、逐轮日志与常规测试在 training/。正式入口为 `V8.scripts` 目录下的 genshin 启动器配合 `-m V8.predict 输入.json 输出.json`。",
         '- generation/ 保存独立计划、有效种子、43 种名义资产、每个安装的原始数据和原生验证收据。generation/COMPLETE.json 和 training/COMPLETE.json 可交叉核对记录总数与各轮覆盖。',
         '- real/results/cells/ 保存 240 个逐次实机预测，四台绝对及相对门限在 benchmarks/RESULTS.json。studies/、external_m800/、challenges/ 的 RESULTS.md 及逐轴数据含专项表现。',
         '- 完整源码保存在 V8/；release/source_and_weights.tar.gz 另存可搬运的源码和权重。大规模数据和原生资产单独保存在服务器，Isaac Sim 和 genshin 是运行环境。V8 独立的 release.json 指向此次训练结果；保留旧研究模型入口。']
    cert=read('studies/INDEPENDENT_AUDIT.json')
    assert cert['checkpoint']==lock['checkpoint_sha256']
    ix=doc.index('## 同工位实机复核');doc[ix:ix]=source_rows(read)
    ix=doc.index('## 文件与复现')
    doc[ix:ix]=build(panel,cert)
    atomic(H/'RESULTS.md','\n'.join(doc)+'\n')
    bundle=read('release/bundle.json')
    reports=['RESULTS.md','training/RESULTS.md','generation/COMPLETE.json','training/COMPLETE.json','real/results/COMPLETE.json','real/manifest.json','benchmarks/RESULTS.json','archive/port_parity.json','audit/independence.json','training/release.json','training/best.pt','real/results/by_cell.csv','release/bundle.json','release/files.json','release/isolated_replay.json','release/source_and_weights.tar.gz','protocol/TRAINING_REQUEST.md','protocol/adopted_sources.sha256']
    reports.extend(['studies/INDEPENDENT_AUDIT.json','studies/CLUSTER_INTERVALS.json','studies/SUPPLEMENTAL_AUDIT.md','studies/source_regressions.csv'])
    for k in panel:reports.extend([k+'/COMPLETE.json',k+'/RESULTS.md'])
    reports.append(collect())
    files={p:sha(H/p) for p in reports}
    release=dict(version='V8',checkpoint='training/best.pt',checkpoint_sha256=lock['checkpoint_sha256'],epoch=lock['epoch'],entrypoint='V8.training.public_api.run_model',packed_entrypoint='V8.geometry_addback.candidate.forward',environment='genshin',source_bundle='release/source_and_weights.tar.gz',bundle_sha256=bundle['sha256'])
    atomic(H/'release.json',json.dumps(release,indent=2)+'\n')
    files['release.json']=sha(H/'release.json');doc=dict(version='V8',status='complete',new_installations=gen['installations'],new_primary_rows=gen['physical_records'],new_checkpoint=training['new_checkpoint'],selected_epoch=lock['epoch'],real_matched_tasks=240,files=files)
    atomic(H/'COMPLETE.json',json.dumps(doc,indent=2)+'\n');print(json.dumps({k:v for k,v in doc.items() if k!='files'}))
if __name__=='__main__':
    while not (H/'studies/SUPPLEMENTAL_AUDIT.md').is_file():time.sleep(12)
    package_source();validate();run()

