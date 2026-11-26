"""Tabulate the locked same-query real tests at each support budget."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/real_support_budgets"
TEST=ROOT/"evaluation/locked_final"
ROBOTS=("UR5","R2700","R3100","R3330")
BUDGETS=(8,16,32,64)
LABELS={"candidate":"Shared model","strong_physical":"Geometric baseline","gtpn_single":"GTPN, single model"}
COLORS={"candidate":"#065d67","strong_physical":"#9a561c","gtpn_single":"#53617b"}
LINES={"candidate":"-","strong_physical":"--","gtpn_single":":"}
MARKERS={"candidate":"o","strong_physical":"s","gtpn_single":"^"}

def sha(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())


def main():
    complete=read(TEST/"finished.json");src=TEST/"seed_metrics.json"
    if sha(src)!=complete["result_sha256"][src.name]:raise ValueError("Real metric file changed")
    selected=read(ROOT/"experiments/final_protocol_v1/selected.json")
    if selected["run"]!=complete["run"]:raise ValueError("Different release")
    rows=defaultdict(dict)
    for r in read(src):
        key=r["robot"],r["budget"],r["method"]
        if r["seed"] in rows[key]:raise ValueError("Duplicate score")
        rows[key][r["seed"]]=r["metrics"]["macro_mae"]
    if any(set(v)!={17,29,41,53,67} for v in rows.values()):raise ValueError("Missing support seed")
    OUT.mkdir(exist_ok=True)
    table=[]
    for (robot,budget,method),v in sorted(rows.items()):
        table.append(dict(robot=robot,support_records=budget,method=method,seeds=len(v),
                          mean_axis_mae_mm=mean(v.values()),support_seed_sd_mm=stdev(v.values())))
    with (OUT/"budgets.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    fig,axes=plt.subplots(1,4,figsize=(10.8,3.15),layout="constrained")
    smry=["# 实机支持记录数量与预测精度","",
          "每个预算在同一机器人、同一批锁定查询上使用五种支持抽样。下表为最终同一份权重在四个独立实机数据集上的三轴宏平均绝对误差，单位mm。支持记录数与支持姿态数在特定采集方案中可能不同。","",
          "|实机|8条|16条|32条|64条|", "|---|---:|---:|---:|---:|"]
    for ax,robot in zip(axes,ROBOTS):
        for method,name in LABELS.items():
            values=[mean(rows[(robot,b,method)].values()) for b in BUDGETS]
            ax.plot(BUDGETS,values,marker=MARKERS[method],markersize=4.5,ls=LINES[method],lw=1.8,color=COLORS[method],label=name)
        ax.set_title(robot,loc="left",weight="semibold",fontsize=11)
        ax.set_xscale("log",base=2);ax.set_xticks(BUDGETS,labels=list(map(str,BUDGETS)));ax.set_ylim(bottom=0)
        ax.grid(axis="y",alpha=.18);ax.spines[["top","right"]].set_visible(False)
        smry.append("|"+robot+"|"+"|".join(f"{mean(rows[(robot,b,'candidate')].values()):.5f}" for b in BUDGETS)+"|")
    axes[0].set_ylabel("Mean absolute axis error (mm)")
    fig.supxlabel("Measured support records per scene",fontsize=10)
    axes[1].legend(loc="upper right",frameon=False,fontsize=7)
    fig.savefig(OUT/"real_support_budgets.png",dpi=190);fig.savefig(OUT/"real_support_budgets.pdf");plt.close(fig)
    smry+=["","普通集合网络、同预算 GTPN、几何、核和零预测的可用单元共同列于 budgets.csv。单元只在正式实验实际有该方法和预算时出现。五次抽样的标准差描述抽取现场记录时的波动；由于测试姿态重叠，它不能当作五台机器人的不确定度。图中各机型采用独立纵轴。64条时的配对分组区间见 reports/final_release 以及 evaluation/locked_final/paired64.json。"]
    (OUT/"README.md").write_text("\n".join(smry)+"\n")
    (OUT/"receipt.json").write_text(json.dumps({"candidate":selected["run"],"metrics_sha256":sha(src),
                 "program_sha256":sha(Path(__file__)),"source_rows":sum(len(v) for v in rows.values()),"reported_cells":len(rows),
                 "outputs":{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!="receipt.json"}},indent=2)+"\n")


if __name__=="__main__":main()

