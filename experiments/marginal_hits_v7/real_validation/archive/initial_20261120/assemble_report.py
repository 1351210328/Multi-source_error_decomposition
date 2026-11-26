"""Verify paired real-data receipts and summarize the frozen V7 real replay."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent
V=H.parent
I=H/'internal/run_20261120_world'
K=H/'kr300'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,s):
    t=p.with_suffix('.tmp');t.write_text(s,encoding='utf-8');t.replace(p)
def main():
    a=read(I/'results.json');b=read(K/'results.json')
    active=read(V/'release.json')['checkpoint_sha256']
    assert sha(V/'bounded_field/release/best.pt')==active==read(I/'protocol.json')['v7_checkpoint']==b['checkpoint']
    assert sha(I/'results.json')==read(I/'verification.json')['results_sha256']
    assert sha(K/'results.json')==read(K/'receipt.json')['results_sha256']
    assert a['all_v6_exact'] and b['v7_v6_six_coordinates_identical_every_row']
    parts={};budgets=('8','16','32','64')
    for code,record in a['models'].items():
        for n in budgets:
            maes=[];zero=[];rms=[];prev=[]
            for seed in (17,29,41,53,67):
                with np.load(I/'cells'/f'{code}_n{n}_s{seed}.npz',allow_pickle=False) as z:
                    t=z['truth'];v=z['total'][:,:3];e=v-t
                    assert np.array_equal(z['total'],z['total_v6'])
                    maes.append(abs(e).mean());zero.append(abs(t).mean());rms.append(np.sqrt((e*e).sum(1).mean()));prev.append(abs(z['historical_total_position']-t).mean())
            assert abs(np.mean(maes)-record[n]['v7']['macro_mae'])<1e-12
            assert abs(np.mean(rms)-record[n]['v7']['vector_rmse'])<1e-12
            parts[code,n]=dict(mae=np.mean(maes),zero=np.mean(zero),rms=np.mean(rms),old=np.mean(prev))
    with (K/'scores_by_workspace_budget_mode.csv').open() as f:kr={(int(r['workspace']),r['mode'],r['support']):r for r in csv.DictReader(f)}
    assert len(kr)==40
    for w in (1,2):
        for n in budgets:
            scores=[]
            for seed in (17,29,41,53,67):
                with np.load(K/'cells'/f'w{w}_local_known_n{n}_s{seed}.npz',allow_pickle=False) as z:
                    t=z['truth'];v=z['total'][:,:3];g=z['query_groups'];_,idx=np.unique(g,return_inverse=True)
                    score=np.bincount(idx,weights=np.abs(v-t).mean(1))/np.bincount(idx)
                    scores.append(score.mean())
            assert abs(np.mean(scores)-float(kr[w,'local_known',n]['v7_mae_mm']))<1e-12
    names={'UR5':'UR5','R2700':'KUKA KR210-R2700-2','R3100':'KUKA KR210-R3100','R3330':'KUKA KR240-R3330'}
    lines=['# V7 实测数据回放','',f"冻结模型 SHA-256 为 `{active}`。在服务器 genshin 环境运行发布推理代码，对四台项目实机和同一台第三方 KR300 的两个工作区进行总位置验证。各数据集内部约定名义值和测量值共用的记录系为本次世界系，原数值不作变换。未重新估计厂房与机器人之间的配准。",'','## 四台项目实机','', '8、16、32、64 条支持分别使用原来五次固定抽样，查询按姿态组隔离。宏 MAE 为三轴绝对残差的平均值，各抽样等权。单位均为 mm。','', '| 数据集 | 不同查询记录数 | 8 条 | 16 条 | 32 条 | 64 条 | 64 条三维 RMS | 零误差预测 MAE | 64 条 GTPN MAE | 历史绝对门限 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for code,name in names.items():
        c=a['comparisons64'][code];m=a['models'][code]['64'];row=[f"{parts[code,n]['mae']:.5f}" for n in budgets]
        lines.append('| '+' | '.join([name,str(m['nq']),*row,f"{parts[code,'64']['rms']:.5f}",f"{parts[code,'64']['zero']:.5f}",f"{c['paired']['reference_macro_mae_mm']:.5f}",f"{c['historical_marker']:.6f}，"+('通过' if c['marker_pass'] else '未通过')])+' |')
    lines+=['','同预算 GTPN 的配对判据为单侧 95% 比值上界不超过 1.10。64 条支持下四台均通过。KUKA KR210-R3100 的历史绝对点门限只有 0.13522667 mm，其 V7 值略高。UR5 命令姿态来自记录，三台 KUKA 的名义姿态由沿用的公开运动学与六轴指令恢复；R3330 的工具平移仅用支持集的指令坐标估计。实测姿态和未知物理参数按缺失处理。','','## 第三方 KR300','', '同区已知载荷使用同工作区支持记录。64 条为 32 个姿态各两个载荷。位置宏 MAE 先在同姿态组内平均、再对姿态组等权。换载误差比较同一指令在 4 kg 和 120 kg 的总位置响应差，单位均为 mm。','','| 工作区 | 不同查询记录数 | 8 条 | 16 条 | 32 条 | 64 条 | V3 的 64 条 MAE | 64 条换载 RMS | V3 的 64 条换载 RMS |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for w in (1,2):
        r=kr[w,'local_known','64'];vs=[float(kr[w,'local_known',n]['v7_mae_mm']) for n in budgets]
        lines.append('| '+' | '.join([str(w),r['query_rows'],*[f'{z:.5f}' for z in vs],*[f'{float(r[p]):.5f}' for p in ('historical_v3_mae_mm','v7_paired_load_rmse_mm','historical_v3_paired_load_rmse_mm')]])+' |')
    lines+=['','| 支持和查询来自不同工作区，64 条支持 | V7 查询区 MAE | 历史 V3 MAE |','|---|---:|---:|']
    for w in (1,2):
        r=kr[w,'workspace_transfer','64'];lines.append(f"| 查询工作区 {w} | {float(r['v7_mae_mm']):.5f} | {float(r['historical_v3_mae_mm']):.5f} |")
    conversions=a['query_draw_evaluations']+b['query_predictions_including_repeated_support_draws_and_modes']
    lines+=['','同区、部分载荷缺失、失去载荷分组、中间质量迁移和跨区已登记条件的全部数字请见 `kr300/scores_by_workspace_budget_mode.csv`。', '', f"项目四机共 {a['total_cells']} 组，KR300 共 {b['all_cells']} 组。计入同一查询在不同条件与支持抽样下的重复评价，两部分合计 {conversions:,} 次真实记录查询，V7 与 V6 在相同世界系输入上的六维总预测逐值相同。旧版 V3 使用历史输入协议，其个别结果与这次世界系推理有差异。",'','这些数据支持总位置及配对换载总响应的验证。没有实测的四来源真值和独立实测姿态，也没有补偿后的再次测量。现有测试记录在历史工作中已经使用，本次工作是冻结 V7 的回放。','','## 复现记录','','- `internal/run_20261120_world/` 保存正式输入协议、逐查询预测、V6 对照、标签、支持和查询 ID、统计量以及独立核验。','- `kr300/` 保存全套工作区及载荷测试、原始预测与标签、逐姿态结果的复现程序、评分表与校验记录。','- `receipt.json` 固定模型标识、两支结果及复核报告校验值。','']
    write(H/'RESULTS.md','\n'.join(lines))
    stat={'checkpoint_sha256':active,'total_query_condition_evaluations':conversions,'world_frame_assumption':'dataset-local fixed reference; no independent facility registration','files':{str(p.relative_to(H)):sha(p) for p in (H/'RESULTS.md',H/'PROTOCOL.md',Path(__file__),I/'results.json',I/'verification.json',I/'protocol.json',K/'results.json',K/'receipt.json',K/'scores_by_workspace_budget_mode.csv')}}
    write(H/'receipt.json',json.dumps(stat,ensure_ascii=False,indent=2)+'\n')
    print(conversions,sha(H/'RESULTS.md'),flush=True)
if __name__=='__main__':main()

