"""Model-minus-parent contrasts for the fresh controlled perturbations and ordinary held-out corpus."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,FormatStrFormatter

S=Path(__file__).resolve().parents[1]
def main():
    blind=json.loads((S/"pairs/response_study_v2/blind/finished.json").read_bytes())
    with (S/"reports/standard_source_shifts.csv").open() as f:std=list(csv.DictReader(f))
    left=[(k.title(),blind["primary"][k]["selected_minus_parent"],*blind["primary"][k]["paired95"]) for k in ("payload","unknown")]
    right=[(r["source"].title(),*map(float,[r["difference"],r["paired_lo95"],r["paired_hi95"]])) for r in std if r["case"]=="test_balanced" and r["unit"]=="mm" and r["source"]!="mean_of_four"]
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.25),layout="constrained",sharex=True)
    for ax,rows,title,color in zip(axes,(left,right),("Flexibility intervention\n22 fresh installations","Absolute source prediction\n427 original test installations"),("#126782","#A24D26")):
        ax.axvline(0,color="#555",lw=.9)
        for j,(name,val,lo,hi) in enumerate(rows):
            ax.errorbar(val,j,xerr=[[val-lo],[hi-val]],fmt="o",capsize=3,color=color,ms=5,lw=1.6)
        ax.set(yticks=np.arange(len(rows)),yticklabels=[x[0] for x in rows],xlabel="Change in vector RMSE (mm)",xlim=(-.092,.044),ylim=(len(rows)-.45,-.55))
        ax.xaxis.set_major_locator(MultipleLocator(.04));ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_title(title,loc="left",fontsize=11,fontweight="semibold",pad=11)
        ax.tick_params(axis="both",labelsize=9);ax.grid(axis="x",color="#dddddd",alpha=.6)
        for k in ("top","right","left"):ax.spines[k].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.suptitle("Source refinement versus the frozen full-data model",fontsize=14,fontweight="semibold")
    fig.text(.5,-.015,"Points are paired model-level means. Bars show 95% cluster bootstrap intervals. Negative values indicate lower error.",ha="center",fontsize=8)
    fig.savefig(S/"reports/source_tradeoff.png",dpi=220,bbox_inches="tight",facecolor="white")
    plt.close(fig)
if __name__=="__main__":main()

