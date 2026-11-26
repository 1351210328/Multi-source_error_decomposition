"""Check every recorded output including unscored rows and summarize the fixed formal experiment."""
import hashlib,json,csv
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2]
H=P/'total_preserve_20261121/geometry_addback'
D=H/'verify/real'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stratum_bootstrap(a,b):
    # Each command is its own UR5 pose group. The same five seeds and 109 poses in both models.
    rng=np.random.default_rng(20261121);rat=[];dif=[]
    for v in range(100):
        seeds=rng.integers(0,a.shape[0],(100,a.shape[0],1))
        positions=rng.integers(0,a.shape[1],(100,1,a.shape[1]))
        x=a[seeds,positions].mean((1,2));y=b[seeds,positions].mean((1,2))
        rat.extend(x/y);dif.extend(x-y)
    return dict(n_pairs=a.size,poses=a.shape[1],seeds=a.shape[0],replicates=10000,seed=20261121,ratio_mean=float(a.mean()/b.mean()),ratio_ci95=np.quantile(rat,[.025,.975]).tolist(),ratio_upper95_one_sided=float(np.quantile(rat,.95)),difference_mean_mm=float(a.mean()-b.mean()),difference_ci95_mm=np.quantile(dif,[.025,.975]).tolist())
def main():
    files=read(D/'cases.json')
    rows=list(csv.DictReader((D/'by_workspace_mode_budget.csv').open()));M=read(D/'COMPLETE.json')
    assert sha(H/'freeze.sha256')==read(D/'protocol.json')['lock_sha']
    posechecks=0; unchanged=0;affected=0;unaffected_other=0
    a=[];h=[]
    old=P/'experiments/marginal_hits_v7/real_validation/internal/run_20261120_world/cells'
    for c in files:
        p=D/'cells'/(c['name']+'.npz')
        assert sha(p)==c['file_sha256']
        with np.load(p) as z:
            t=z['candidate'];b=z['baseline'];s=z['candidate_parts'];q=z['baseline_parts']
            assert np.array_equal(s[:,:3],q[:,:3]) and np.array_equal(s[:,:,3:],q[:,:,3:]) and np.array_equal(t[:,3:],b[:,3:])
            if np.array_equal(t,b) and np.array_equal(s,q):unchanged+=1
            else:affected+=1
            if c['arm']!='UR5':
                assert np.array_equal(t,b) and np.array_equal(s,q);unaffected_other+=1
            posechecks+=len(t)
            if c['arm']=='UR5' and c['budget']==64:
                with np.load(old/p.name) as base:
                    for name in ('support','query','truth'):assert np.array_equal(z[name],base[name])
                    assert len(np.unique(base['group']))==len(base['query'])==109
                    a.append(np.abs(t[:,:3]-z['truth']).mean(1));h.append(np.abs(base['total'][:,:3]-z['truth']).mean(1))
    boot=stratum_bootstrap(np.stack(a),np.stack(h))
    result=dict(independent_control_files=len(files),full_query_exposures_including_masked=posechecks,scored_query_exposures=sum(c['scored'] for c in files),all_tensor_unchanged_cases=unchanged,changed_cases=affected,non_ur5_exact_cases=unaffected_other,source_conservation='All three named mechanisms and every orientation output byte-equal in all 240 arrays. The old real records do not have source truth for the fourth field.',ur5_64_vs_historical_v7_paired_bootstrap=boot)
    (D/'audit.json').write_text(json.dumps(result,indent=2))
    lines=['# 直接几何接回的实机配对复核','','每个支持数下用五个固定抽样种子，支持和查询取自同一工位。四台内部机器人按记录和XYZ等权。KR300按姿态组等权，再给XYZ等权。共240个任务、48个按预算和模式的均值。每个查询的两套总预测、四个来源、真实总位置误差和记录序号均被保存。','','| 工位 | 支持数 | 历史最优(mm) | 重构V7(mm) | 几何接回(mm) | 修正查询次数 |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if not r['history_best_mm']:continue
        lines.append(f"| {r['arm']} | {r['budget']} | {float(r['history_best_mm']):.6f} | {float(r['base_mae_mm']):.6f} | {float(r['new_mae_mm']):.6f} | {r['changed_query_exposures']}/{r['scored_query_exposures']} |")
    lines+=['',f"其余五处工位的全部 {unaffected_other} 个任务中，查询总预测、各分量和各姿态输出逐数相同。UR5的20个任务中有 {affected} 个实际改变。实机没有逐来源真值。", '',f"UR5、64条支持下，与历史 V7 对同109个测试姿态、五次支持抽样进行配对自举，以种子和姿态分别重采样1万次。MAE差 {boot['difference_mean_mm']:+.6f} mm，95%双侧区间 {boot['difference_ci95_mm'][0]:+.6f} 至 {boot['difference_ci95_mm'][1]:+.6f} mm；比值 {boot['ratio_mean']:.5f}，95%单侧上界 {boot['ratio_upper95_one_sided']:.5f}。这一结果描述本批历史复核记录，跨现场结论需要独立数据。",'','证据包括 by_workspace_mode_budget.csv 的48条件对照，cells/中的240份逐记录预测，audit.json中的逐值核查和配对区间，及 protocol.json 的冻结哈希。']
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    M['digests'].update({f:sha(D/f) for f in ('audit.json','RESULTS.md')});(D/'COMPLETE.json').write_text(json.dumps(M,indent=2))
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
