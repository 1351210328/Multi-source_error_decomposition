"""Compile the frozen outcomes, including adverse results, into tables and a Chinese research summary."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics as stats
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports"/"final_release"
ROBOTS=("UR5","R2700","R3100","R3330")
SOURCES=("installation","joint","payload","unknown")


def load(p):return json.loads(p.read_bytes())
def digest(p):return sha256(p.read_bytes()).hexdigest()


def table(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    selected=load(HERE/"selected.json");name=selected["run"]
    real=ROOT/"evaluation"/"locked_final"
    real_done=load(real/"finished.json");paired=load(real/"paired64.json")
    native=HERE/"locked_native_interventions";native_done=load(native/"finished.json")
    sim=HERE/"locked_simulation";sim_done=load(sim/"finished.json")
    primary=load(sim/"summary.json")["groups"]
    if real_done["run"]!=name or real_done["jobs"]!=80 or native_done["parents"]!=8:
        raise ValueError("Final real or native scope differs")
    if digest(native/"results.jsonl")!=native_done["results_sha256"] or digest(real/"paired64.json")!=real_done["result_sha256"]["paired64.json"]:
        raise ValueError("Final outcome hash mismatch")
    if digest(sim/"summary.json")!=sim_done["summary_sha256"]:raise ValueError("Primary simulator hash mismatch")
    OUT.mkdir(parents=True,exist_ok=True)
    real_rows=[]
    for robot in ROBOTS:
        r=paired[robot];single=r["gtpn_single"];ens=r["gtpn_ensemble"]
        real_rows.append(dict(robot=robot,candidate_mm=single["candidate_macro_mae_mm"],historical_mean_mm=selected["reference"][robot]["historical_macro"],
              historical_limit_mm=r["historical_marker_mm"],within_historical_marker=r["observed_within_historical_marker"],
              gtpn_single_mm=single["comparator_macro_mae_mm"],gtpn_ensemble_mm=ens["comparator_macro_mae_mm"],geometry_mm=r["strong_physical"]["comparator_macro_mae_mm"],
              matched_ensemble_ratio=ens["ratio"],matched_ensemble_ratio_upper95=ens["ratio_upper95"],matched_single_ratio_upper95=single["ratio_upper95"],
              candidate_low=ens["candidate_mae_interval_95_mm"][0],candidate_high=ens["candidate_mae_interval_95_mm"][1],
              query_poses=ens["n_query_records"],query_groups=ens["n_groups"]))
    table("real_64.csv",real_rows)
    comp_rows=[]
    for key,record in primary.items():
        method,layout,frame,mask,budget=key.split("|")
        m=record["model_macro"]
        for source in SOURCES:
            if source+".error_position_rmse_mm" not in m:continue
            comp_rows.append(dict(method=method,layout=layout,frame=frame,mask=mask,budget=int(budget),source=source,installations=record["installations"],
                                  error_mm=m[source+".error_position_rmse_mm"],signal_mm=m[source+".truth_position_rms_mm"],
                                  error_deg=m[source+".error_rotvec_rmse_deg"],signal_deg=m[source+".truth_rotvec_rms_deg"]))
    table("sources.csv",comp_rows)
    measurement=defaultdict(lambda:defaultdict(list))
    for line in (native/"results.jsonl").open():
        r=json.loads(line)
        k=(r["mechanism"],r["frame"],r["profile"],r["budget"])
        measurement[k][r["parent"]].append([r["matched_response_rms_mm"],r["matched_prediction_delta_rmse_mm"],
                         r["matched_rotation_effect_geodesic_rmse_deg"],r["source_effect_vector_rmse_mm"]["payload"]])
    native_rows=[]
    for (mechanism,frame,profile,n),parents in sorted(measurement.items()):
        a=np.mean([np.mean(s,axis=0) for s in parents.values()],axis=0)
        native_rows.append(dict(mechanism=mechanism,frame=frame,profile=profile,records=n,parents=len(parents),response_mm=a[0],
                                response_error_mm=a[1],rotation_effect_error_deg=a[2],payload_effect_error_mm=a[3]))
    table("native_interventions.csv",native_rows)
    g=primary["candidate|distinct_poses|scene|position_only|64"]["model_macro"]
    top=selected["virtual_test"]
    run=ROOT/"runs"/name;pool=load(run/"physical_splits.json")["entries"];cover=load(run/"training_coverage.json")
    date=real_done["completed_utc"]
    header=["# 多机械臂固定现场误差分解的冻结验证","",f"统一权重为 `runs/{name}/best.pt`。权重指纹为 `{selected['audit']['weights_sha256']['best.pt']}`。最后一组实机结果在 {date} 提交。","",
            "## 独立实机总位置预测","",
            "每个固定现场给64条支持观测。单位为mm，分数为三个坐标轴的平均绝对误差。历史列基于第一篇论文的表3和表7。重建GTPN与候选使用相同支持记录和查询划分。比值上限为按支持抽样与查询近邻组配对重抽的单侧95%上限。","",
            "| 机型 | 候选 | 历史 | 历史+10% | 同预算GTPN五初始化集成 | 候选/集成上限 | 物理对照 |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in real_rows:header.append(f"| {r['robot']} | {r['candidate_mm']:.5f} | {r['historical_mean_mm']:.5f} | {r['historical_limit_mm']:.5f} | {r['gtpn_ensemble_mm']:.5f} | {r['matched_ensemble_ratio_upper95']:.3f} | {r['geometry_mm']:.5f} |")
    hpass=sum(r["within_historical_marker"] for r in real_rows);matched=sum(r["matched_ensemble_ratio_upper95"]<=1.1 for r in real_rows)
    header+=["",f"四个实机中有{hpass}个在历史工作界限以内，有{matched}个对同预算重建GTPN集成的上侧比值不超过1.10。结果按机型分别解释。真实记录提供总位置标签，实机来源、真实姿态与补偿加工精度仍需要额外测量。","",
         "## 独立虚拟安装的分量预测","",f"正式标准清单有4,300个固定安装。完整既定测试覆盖{sim_done['all_planned_installations']}个安装和{sim_done['all_planned_cases']}项任务，主确认性统计覆盖较早2,504安装之外的{sim_done['fresh_installations']}个测试安装。各机型在汇总时权重相同。","",
         f"在工作站系、仅有位置观测、64条记录覆盖64个姿态时，总位置向量RMSE为{g['position_vector_rmse_mm']:.4f} mm，总姿态测地RMSE为{g['orientation_geodesic_rmse_deg']:.4f}°。","",
         "| 来源 | 位置误差 / mm | 位置真值量级 / mm | 姿态贡献误差 / ° |","|---|---:|---:|---:|"]
    for source in SOURCES:
        header.append(f"| {source} | {g[source+'.error_position_rmse_mm']:.4f} | {g[source+'.truth_position_rms_mm']:.4f} | {g[source+'.error_rotvec_rmse_deg']:.5f} |")
    header+=["", "其余支持预算、信息缺失模式、配对负载、同预算集合基线与传统模型见锁定仿真完整统计。同预算对照按相同安装、同一支持和相同查询比较。弱信号来源结合其真实量级解读。","",
             "## 数据、实现与复现","",f"选中模型的冻结池有{len(pool):,}个安装与{sum(v['rows'] for v in pool.values()):,}条记录。该次训练实际访问{cover['distinct_training_installations']:,}个安装、{cover['distinct_training_models']}个型号、{cover['distinct_support_or_query_records']:,}条不同的支持或查询记录，其中{cover['distinct_labelled_query_records']:,}条用于查询监督。",
             "",f"原生机制测试有{native_done['parents']}个完整独立父安装和{native_done['matched_cases']}个配对评价，逐项换质心、非线性柔顺及联合干预的响应误差保存在 native_interventions.csv。独立的品牌、几何和家族试验使用各自从头训练的权重。","",
             "代码及推导见 versions/v012/DESIGN.md 和 experiments/public_certification_v1/DERIVATION.md。早期受划分变量影响的实验已从正式结论排除，追溯见 audit/README.md。训练与预测使用服务器 genshin。"]
    (OUT/"结果.md").write_text("\n".join(header)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(10.3,4.2),layout="constrained")
    x=np.arange(4);w=.24
    for j,(v,c,desc) in enumerate((("signal_mm","#acb5bd","Source magnitude"),("error_mm","#086a73","Prediction error"))):
        a=[r for r in comp_rows if r["method"]=="candidate" and r["layout"]=="distinct_poses" and r["frame"]=="scene" and r["mask"]=="position_only" and r["budget"]==64]
        axes[0].bar(x+(j-.5)*w,[[r[v] for r in a if r["source"]==s][0] for s in SOURCES],w,color=c,label=desc)
    axes[0].set(xticks=x,xticklabels=["Installation","Joint offset","Payload","Unknown"],ylabel="Position vector RMS (mm)",title="Source contributions in simulation")
    for j,(v,c,desc) in enumerate((("candidate_mm","#086a73","Shared model"),("gtpn_ensemble_mm","#b27834","Matched GTPN"),("historical_mean_mm","#acb5bd","Historical reference"))):
        axes[1].bar(x+(j-1)*w,[r[v] for r in real_rows],w,color=c,label=desc)
    axes[1].set(xticks=x,xticklabels=ROBOTS,ylabel="Mean absolute axis error (mm)",title="Independent real position measurements")
    for ax in axes:ax.legend(frameon=False,fontsize=8);ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"final_results.png",dpi=200);fig.savefig(OUT/"final_results.pdf");plt.close(fig)
    record={"candidate":name,"selection_sha256":digest(HERE/"selected.json"),"real_test":real_done,"simulation_test":sim_done,"native_test":native_done,
            "historical_markers_met":hpass,"paired_ensemble_markers_met":matched,
            "files":{p.name:digest(p) for p in OUT.iterdir() if p.is_file() and p.name!="receipt.json"}}
    (OUT/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":main()
