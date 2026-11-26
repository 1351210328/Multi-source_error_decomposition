"""Generate a source-resolved simulation and real-data figure from completed, fixed runs."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(virtual,real,output,split):
    output.mkdir(exist_ok=False,parents=True)
    vs=json.loads((virtual/"summary.json").read_bytes())
    real_rows=[json.loads(l) for l in (real/"metrics.jsonl").read_text().splitlines()]
    colors=["#16697a","#db8c3d","#605988","#568353"]
    src=("installation","joint","payload","unknown")
    fig,axes=plt.subplots(1,3,figsize=(14.2,4.2),layout="constrained")
    exported=[]
    x=np.arange(4);w=.245
    for j,(prof,key,label,c) in enumerate([("position_only","truth_position_rms_mm","Source RMS","#b0bac0"),
        ("position_only","error_position_rmse_mm","Position support","#16697a"),("full","error_position_rmse_mm","All available fields","#db8c3d")]):
        row=vs["groups"][f"scene|{prof}|64"]["model_macro"]
        values=[row[s+"."+key] for s in src];axes[0].bar(x+(j-1)*w,values,w,label=label,color=c)
        exported.extend([["A",prof,s,key,v] for s,v in zip(src,values)])
    axes[0].set_xticks(x,["Installation","Joint offset","Payload","Unknown"],rotation=12)
    axes[0].set_ylabel("Position (mm)");axes[0].set_title("A   Source-wise prediction",loc="left")
    axes[0].legend(frameon=False,fontsize=8)
    for fi,frame in enumerate(("scene","actual_base")):
        for pi,profile in enumerate(("full","position_only")):
            pts=sorted((int(k.split("|")[2]),v["model_macro"]["position_vector_rmse_mm"])
                       for k,v in vs["groups"].items() if k.startswith(frame+"|"+profile+"|"))
            if not pts:continue
            budget,values=zip(*pts)
            axes[1].plot(budget,values,linestyle=["-","--"][pi],marker=["o","s"][fi],linewidth=1.8,
                color=colors[fi],label=f'{["Workstation","Actual base"][fi]}, {["full","position only"][pi]}')
            exported.extend([["B",frame,profile,n,v] for n,v in pts])
    axes[1].set_xlabel("Support records");axes[1].set_ylabel("Vector RMSE (mm)")
    axes[1].set_title("B   Simulated TCP position",loc="left");axes[1].legend(frameon=False,fontsize=8)
    by=defaultdict(list)
    for row in real_rows:by[row["robot"],row["budget"]].append(row["metrics"]["macro_mae"])
    for i,robot in enumerate(("UR5","R2700","R3100","R3330")):
        budgets=sorted(n for name,n in by if name==robot)
        vals=np.array([by[robot,n] for n in budgets])
        axes[2].plot(budgets,vals.mean(1),marker=["o","s","^","D"][i],c=colors[i],label=robot)
        axes[2].fill_between(budgets,vals.min(1),vals.max(1),color=colors[i],alpha=.12)
        exported.extend([["C",robot,"mean_absolute_axis_error_mm",n,float(v)] for n,v in zip(budgets,vals.mean(1))])
    axes[2].set_ylabel("Mean absolute axis error (mm)");axes[2].set_xlabel("Measured support records")
    axes[2].set_title("C   Real TCP position",loc="left");axes[2].legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",color="#e0e4e6",linewidth=.6);ax.set_axisbelow(True);ax.tick_params(labelsize=8)
    fig.suptitle("Fixed-weight prediction on "+split+" data",fontsize=14)
    fig.savefig(output/"prediction_summary.png",dpi=220);fig.savefig(output/"prediction_summary.pdf");plt.close(fig)
    with (output/"figure_data.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["panel","series_or_frame","quantity_or_source","budget_or_metric","value"]);writer.writerows(exported)
    hash_=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    cfg={"virtual":str(virtual.resolve()),"virtual_summary_sha256":hash_(virtual/"summary.json"),
         "real":str(real.resolve()),"real_metrics_sha256":hash_(real/"metrics.jsonl"),"split":split}
    (output/"source.json").write_text(json.dumps(cfg,indent=2)+"\n")
    (output/"caption.md").write_text(
        f"固定权重模型在{split}分区的逐来源与总位置预测。面板A采用工作站系、64条支持观测，灰柱为各来源的真值向量均方根，"
        "其余两列为仅位置支持和完整可用信息的分量向量RMSE。面板B的两种坐标系来自同一物理安装的重算视图，先按安装和型号汇总。"
        "面板C表示四个真实机型三个坐标轴绝对误差的均值，折线在五个支持抽样种子上求平均，阴影为其范围。"
        "实测没有独立姿态和来源真值，面板C只反映总位置预测。各图的数值和输入文件指纹随图保存。\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--virtual",type=Path,required=True)
    p.add_argument("--real",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=("development","held-out test"),required=True)
    a=p.parse_args();main(a.virtual,a.real,a.output,a.stage)
