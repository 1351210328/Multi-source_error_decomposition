"""Summarize all frozen endpoints, including the ten exact-support first-paper comparisons."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from kr300 import HERE,data,sha,stable
from protocol import pair_ids
from score_external import METHODS,atomic,read,check_lock

LABEL={"zero":"零误差基线","physical":"线性物理辨识","gp":"高斯过程","physical_gp":"物理 + GP","robust_geometry":"鲁棒几何","knn":"近邻",
    "extra_trees":"随机树集成","set_total":"集合网络，仅总量（历史训练）","set_parts":"集合网络，四源（历史训练）",
    "set_total_full":"集合网络，仅总量（全量训练）","set_parts_full":"集合网络，四源（全量训练）","v012_standard":"旧 v012（全量）",
    "reference_839":"839 场景、种子 41","parent":"4300 场景主模型","candidate":"内部锁定模型","GTPN":"GTPN，现场 64 条训练"}
def dump_csv(path,values):
    pd.DataFrame(values).to_csv(path,index=False)

def gtpn_comparison(db,work,seed,method):
    k=f"w{work}_local_known_n64_s{seed}"
    source=HERE/"gtpn64"/k/"pred.npz" if method=="GTPN" else HERE/"scores"/k/(method+".npz")
    with np.load(source) as f:
        q=f["ids"];y=f["pred"][:,:3];s=f["support"]
    ref=read(HERE/"tasks.json")[k]
    assert list(s)==ref["support_ids"] and stable(*map(int,q))==ref["query_sha256"]
    true=db["observed"][q]-db["nominal"][q];err=y-true
    _,idx=np.unique(db["group"][q],return_inverse=True)
    bygroup=np.bincount(idx,weights=np.abs(err).mean(1))/np.bincount(idx)
    ind={a:i for i,a in enumerate(q)}
    l,r=np.array([[ind[a],ind[b]] for a,b in pair_ids(db,q)[120.]]).T
    delta=np.square(err[r]-err[l]).sum(1)
    return bygroup,delta
def main():
    decision=check_lock();done=read(HERE/"finished.json")
    assert done["candidate"]["weights_sha256"]==decision["weights_sha256"]
    assert len(read(HERE/"gtpn64/complete.json"))==10
    assert read(HERE/"mass_completion.json")["candidate_sha256"]==decision["weights_sha256"]
    db=data();tab=pd.read_csv(HERE/"paired_pose_intervals.csv")
    pair=pd.read_csv(HERE/"per_cell_load_response.csv")
    known=tab.query("mode=='local_known' and support==64")
    agg=[];extra=[]
    for ws in (1,2):
        reg={}
        for meth in ("candidate","GTPN"):
            zipped=list(zip(*[gtpn_comparison(db,ws,s,meth) for s in (17,29,41,53,67)]))
            reg[meth]=[np.mean(t,axis=0) for t in zipped]
        for k,metric in enumerate(["group_balanced_XYZ_MAE","paired_delta_vector_RMSE"]):
            a=reg["candidate"][k];b=reg["GTPN"][k]
            trans=(lambda x:x) if k==0 else np.sqrt
            # Shared index per resample preserves exact per-pose paired comparisons within a workspace.
            rng=np.random.default_rng(int(stable("kr300-gtpn-ci",ws,metric)[:12],16))
            idx=rng.integers(0,len(a),size=(2000,len(a)))
            av,bv=trans(a.mean()),trans(b.mean());diff=trans(a[idx].mean(1))-trans(b[idx].mean(1));lo,hi=np.quantile(diff,[.025,.975])
            ca=known.query("workspace==@ws and reference=='parent' and metric==@metric").iloc[0]
            assert abs(ca.candidate_mm-av)<1e-11
            extra.append(dict(workspace=ws,mode="local_known",support=64,metric=metric,reference="GTPN",n_pose_clusters=len(a),
                candidate_mm=av,reference_mm=bv,candidate_minus_reference_mm=av-bv,paired95_low_mm=lo,paired95_high_mm=hi))
    dump_csv(HERE/"paired_GTPN64.csv",extra)
    full=pd.concat([known,pd.DataFrame(extra)],ignore_index=True)
    metrics=["group_balanced_XYZ_MAE","paired_delta_vector_RMSE"]
    lines=["# 第三方实测 KR300 外部验证","","内部锁定候选为 "+decision["candidate"]+"，权重 SHA-256 为 `"+decision["weights_sha256"]+"`。"
      +" 同一台机器人有两个工作区。每区 3,300 条激光跟踪仪位置记录。按姿态组隔离后，工作区 1、2 分别有 2,311 和 2,335 条留出查询。"
      +" 所有支持样本、查询姿态、方法和聚合口径都在两个内部锁放行前登记。","","## 相同 64 条支持记录的比较","",
      "每次给 32 个姿态各两条已知载荷记录，重复五个预设支持抽样。位置为对姿态组等权的三轴 MAE，换载为相同指令 4→120 kg 的三维位移差 RMSE，单位均为 mm。",
      "","| 方法 | 工作区1位置 | 工作区2位置 | 工作区1换载 | 工作区2换载 |","|---|---:|---:|---:|---:|"]
    def get(t,w,met,m,f):return t.query("workspace==@w and metric==@met and reference==@m").iloc[0][f]
    for method in (*METHODS,"GTPN"):
        v=[get(full,w,met,method,"reference_mm") for met in metrics for w in (1,2)]
        lines.append("| "+LABEL[method]+" | "+" | ".join(f"{a:.4f}" for a in v)+" |")
    lines.extend(["","## 对照差与区间","","下表为锁定模型减去相应方法，单位 mm。负值表示该端点误差较低。95% 区间按同一关节姿态成对重抽 2,000 次，条件限定于这台机器和既定支持抽样。",
        "","| 方法 | 工作区 | 位置差及 95% 区间 | 换载差及 95% 区间 |","|---|---:|---:|---:|"])
    for m in ("parent","physical","gp","physical_gp","robust_geometry","set_total_full","set_parts_full","GTPN"):
        for w in (1,2):
            f=lambda met:"{:.4f} [{:.4f}, {:.4f}]".format(*(get(full,w,met,m,x) for x in ("candidate_minus_reference_mm","paired95_low_mm","paired95_high_mm")))
            lines.append(f"| {LABEL[m]} | {w} | {f(metrics[0])} | {f(metrics[1])} |")
    lines.extend(["","## 遮挡、负载与跨区检验","","下表给出锁定模型在 64 条支持记录下的结果；全部 8、16、32、64 条预算及方法见 paired_pose_intervals.csv。"
                 +"中间质量插值检验的支持只含两端负载；位置只统计目标中间质量，换载使用 4→中档差。跨工作区检验仅统计共有的两端负载。"
                 ,"","| 测试条件 | 工作区1位置 | 工作区2位置 | 工作区1换载 | 工作区2换载 |","|---|---:|---:|---:|---:|"])
    for m,desc in [("local_known","质量已知"),("local_masked","组别可见，质量遮挡"),("local_unlabelled","组别与质量同时遮挡"),
        ("middle_mass_transfer","中间质量留出"),("workspace_transfer","仅用另一工作区支持")]:
        t=tab.query("mode==@m and support==64");v=[get(t,w,met,"parent","candidate_mm") for met in metrics for w in (1,2)]
        lines.append("| "+desc+" | "+" | ".join(f"{a:.4f}" for a in v)+" |")
    lines.extend(["","4→120 kg 的实测位移差向量 RMS 为 "+ "、".join(f"工作区{w} {pair.query('workspace==@w and mass_kg==120 and mode==\"local_known\"').true_rms_mm.iloc[0]:.4f} mm" for w in (1,2))+"。",
        f"原主模型和锁定候选在 {done['tasks']} 个条件中有 {done['exact_parent_total_cells']} 个条件的六维总预测逐元素位级相同，最大绝对差为 {done['max_parent_total_delta_all_six']:.8g}。"
        +" 外部测量提供 XYZ；四个来源、实测姿态和质心缺少可独立核验的标签。换载差检验测得总响应。","","## 公布的质量补全","","| 条件 | 遮挡组次 | 给出数值 | 保留未决 | 已给出数值的质量 MAE（kg） |","|---|---:|---:|---:|---:|"])
    for rec in read(HERE/"mass_completion.json")["results"]:
        if rec["method"]!="candidate":continue
        err=rec["mae_only_for_published_kg"];num="—" if err is None else f"{err:.3f}"
        lines.append("| "+("三档全部遮挡" if rec["mask"]=="all_hidden" else "仅遮挡中档")+" | "+" | ".join(str(x) for x in (rec["hidden_group_instances"],rec["published_group_instances"],rec["unresolved"],num))+" |")
    lines.extend(["","同一质量在多个支持抽样中重复出现；组次反映模型在不同支持条件下的输出，不表示新的独立实物负载。"
        +"公式 `质量×柔顺性` 的尺度在全部质量与柔顺性同时缺失时无法仅靠位移唯一确定。各支持本身只有位置实测。"
        ,"","[数据与许可](https://doi.org/10.57745/DWUC0H) · [名义运动学与测量说明](https://doi.org/10.1007/s10846-023-01980-6)",""])
    dest=HERE/"第三方KR300实测结果.md"
    dest.write_text("\n".join(lines))
    files=["finished.json","gtpn64/complete.json","mass_completion.json","paired_GTPN64.csv",dest.name,"registration.json","admission.json","frozen_protocol.json"]
    atomic(HERE/"complete.json",dict(candidate=decision["candidate"],weights_sha256=decision["weights_sha256"],
         n_common_methods=len(METHODS),n_tasks=done["tasks"],extra_GTPN64=10,files_sha256={n:sha(HERE/n) for n in files}))
    print("External verification archived",dest.name,flush=True)
if __name__=="__main__":
    main()
