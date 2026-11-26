"""Archive complete direct evaluation and atomically register a passing release."""
import hashlib,json,os
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[1];E=H/'evaluation';M=H/'bounded_field/release'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,text):
    tmp=p.with_suffix('.publish_tmp');tmp.write_text(text);tmp.replace(p)
def dump(p,o):write(p,json.dumps(o,indent=2,ensure_ascii=False)+'\n')
def pcent(x):return f'{100*x:.2f}%'
def pair(x):return ' | '.join(pcent(i) for i in x)
def main():
    results={r:read(E/r/'results.json') for r in ('development','calibration','test')}
    for role,doc in results.items():
        receipt=read(E/role/'receipt.json')
        if receipt['lock']!=sha(M/'lock.json') or receipt['results']!=sha(E/role/'results.json') or not doc['exact_total_6d_equal_all_queries']:
            raise ArithmeticError('Release evaluation mismatch')
    test=results['test'];ta=test['all'];assert ta['trials']==61629480 and ta['hits'][0]==41591861 and test['met'] and results['development']['met']
    iface=read(E/'public_checks.json');assert iface['base_frame_rejected'] and len(iface['cases'])==18
    alternate=read(E/'transfer.json')
    txt=['# 世界系位置来源预测的 70% 单轴验收','',f"在 427 个测试安装、{test['unique_rows']:,} 条不同查询记录上，V7 有 {ta['hits'][1]:,} / {ta['trials']:,} 个来源坐标的残差绝对值不超过 0.158004 mm，合并比例为 **{pcent(ta['fraction'][1])}**。同条件下 V6 为 {pcent(ta['fraction'][0])}。验收要求至少 43,140,636 项命中。",'','| 数据角色 | 安装数 | 原始记录数 | 六档合并比较次数 | V6 | V7 |','|---|---:|---:|---:|---:|---:|']
    for k,name in [('development','开发'),('calibration','留出校准'),('test','固定测试')]:
        o=results[k];txt.append(f"| {name} | {o['installations']} | {o['unique_rows']:,} | {o['all']['trials']:,} | {pair(o['all']['fraction'])} |")
    txt+=['','| 测试支持记录数 | V6 | V7 | V7 命中数 | 比较次数 |','|---:|---:|---:|---:|---:|']
    for k,o in test['by_support'].items():txt.append(f"| {k} | {pair(o['fraction'])} | {o['hits'][1]:,} | {o['trials']:,} |")
    txt+=['','| 测试位置来源 | V6 | V7 | V6 三维残差 RMS（mm） | V7 三维残差 RMS（mm） |','|---|---:|---:|---:|---:|']
    for i,k in enumerate(['安装','关节零偏','负载响应','未知误差场']):
        txt.append(f"| {k} | {pcent(ta['by_source_fraction'][0][i])} | {pcent(ta['by_source_fraction'][1][i])} | {ta['source_vector_RMS_mm'][0][i]:.5f} | {ta['source_vector_RMS_mm'][1][i]:.5f} |")
    txt+=['','| 测试输入条件 | V6 | V7 |','|---|---:|---:|']
    for k,zh in [('full','机械参数、负载和支持实测姿态均给出'),('orientation_hidden','机械参数和负载给出，支持实测姿态缺失'),('load_hidden','机械参数给出，负载信息缺失'),('scene_hidden','机械参数缺失，负载和支持实测姿态给出'),('position_only','机械参数、负载和支持实测姿态都缺失'),('mixed','各可选字段按掩码部分给出')]:txt.append(f"| {zh} | {pair(test['by_profile'][k]['fraction'])} |")
    ci=test['paired_gain_ci'];bound=test['installation_bootstrap_95pct']
    txt+=['',f"V7 在测试集的三维总位置残差均值为 {ta['mean_total_vector_residual_mm']:.6f} mm，向量 RMS 为 {ta['total_vector_RMS_mm']:.6f} mm。全部 {ta['query_budget_pairs']:,} 个查询与支持规模组合的总位置、总姿态和各来源姿态输出与 V6 逐元素相同。四来源的世界位置向量之和与总量的最大浮点差为 {test['max_closure_mm']:.9f} mm。",'',f"按完整安装配对重采样，V7 合并达标率的 95% 区间为 {pcent(bound[0][1])} 至 {pcent(bound[1][1])}。相对 V6 的提升区间为 {100*ci[0]:.2f} 至 {100*ci[1]:.2f} 个百分点。不同支持数量、姿态与重复测量间的相关性随同一安装保留。",'',f"额外用另一种误差规律和 8 套独立构造的几何结构、16 个安装检验。合并达标率由 {pcent(alternate['pooled'][0])} 变为 {pcent(alternate['pooled'][1])}。70% 的正式结论对应主仿真数据的留出安装。实机上尚缺可核验的四来源真值。",'','## 复现','', '部署入口为 `predict_world.py`，冻结权重和含先验的推理代码在 `bounded_field/release`，模型推导与完整数据划分见 [METHOD.md](METHOD.md)。开发、校准和测试的整数分子、分母及各安装校验和位于 `evaluation`。开发和测试各自使用原有支持预算与姿态分组。测试安装已用于前序模型的历史报告；本次权重、场参数、推断规则和阈值均先锁定，随后执行对照。校准安装未用于 V7 拟合与选择。','']
    write(H/'RESULTS.md','\n'.join(txt))
    files=[H/'RESULTS.md',H/'DEVELOPMENT_COMPARISON.md',H/'METHOD.md',H/'PROTOCOL.md',H/'predict_world.py',H/'evaluate.py',H/'bounded_field/training_ablation.json',E/'public_checks.json',E/'transfer.json',M/'lock.json',*[E/r/name for r in results for name in ('results.json','receipt.json','protocol.json')]]
    doc={'checkpoint':str((M/'best.pt').relative_to(R)),'checkpoint_sha256':sha(M/'best.pt'),'code_dir':str((M/'code').relative_to(R)),'world_entry':str((H/'predict_world.py').relative_to(R)),'predecessor':'experiments/source_identification_v6/release.json','objective':'world-frame pooled source-coordinate accuracy with frozen total','threshold_mm':.158004,'required_fraction':.70,'test_hits':ta['hits'][1],'test_trials':ta['trials'],'files_sha256':{str(p.relative_to(H)):sha(p) for p in files}}
    dump(H/'release.json',doc)
    active=R/'manifests/active_world_model.json';old=read(active);this=str((H/'release.json').relative_to(R))
    if old['release'] not in (doc['predecessor'],this):raise RuntimeError('Active model changed externally')
    if old['release']==doc['predecessor'] and old['release_sha256']!=sha(R/doc['predecessor']):raise RuntimeError('Previous release failed integrity check')
    dump(active,{'release':this,'release_sha256':sha(H/'release.json'),'role':'world-only research model with frozen total; pooled 70% source-coordinate criterion on held-out standard simulations'})
    readme=R/'README.md';contents=readme.read_text();marker='## 当前世界坐标误差来源识别实验'
    paragraph='## 当前世界坐标系四来源单轴预测模型\n\n正式门限为在 ±0.158004 mm 内命中四来源所有位置单轴预测的 70%。完整测试结果、保留的总误差精度及跨生成规律检验见 [V7 验收报告](experiments/marginal_hits_v7/RESULTS.md)。当前模型入口见 [active_world_model.json](manifests/active_world_model.json)。\n\n## V6 世界坐标误差来源识别实验'
    if marker in contents:write(readme,contents.replace(marker,paragraph,1))
    assert sha(R/read(active)['release'])==read(active)['release_sha256']
    print('Published',ta['fraction'],doc['checkpoint_sha256'],flush=True)
if __name__=='__main__':main()

