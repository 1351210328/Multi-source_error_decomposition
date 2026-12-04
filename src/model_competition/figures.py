"""Create reproducible budget curves from final aggregate rows only."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.models.ger_v0.data import BUDGETS, json_read

COLORS = {"A": "#42668b", "B": "#bf5d22", "C": "#0b826a", "D": "#7943a2"}
STYLES = {"A": "-", "B": "-", "C": "-", "D": "--"}


def curves(folder):
    manifest = json_read(folder / "run_manifest.json")
    if manifest["validation"]["validation_installations"] != 2120:
        raise ValueError("Expected full Validation")
    with (folder / "validation_metrics.csv").open(encoding="utf8", newline="") as stream:
        cells = {(row["model"], row["task"], int(row["budget"])): row
                 for row in csv.DictReader(stream) if row["view"] == "full"}
    for group, panels in {
        "sources": [("G", "G · normalized RMSE"), ("E", "E · normalized RMSE"),
                    ("Y", "Y · normalized RMSE"), ("R", "R · normalized RMSE"),
                    ("position_mm", "TCP position RMSE (mm)"), ("rotation_rad", "Rotation RMSE (rad)")],
        "probability": [("marginal_nll", "Marginal NLL / dimension"), ("joint_nll", "Joint NLL / dimension"),
                        ("es", "Energy score"), ("vs", "Variogram score"),
                        ("coverage_error", "Mean absolute coverage gap"), ("width_std", "Mean standardized width"),
                        ("marginal_cov_error", "Marginal covariance error"),
                        ("cross_cov_error", "Cross-site covariance error")],
    }.items():
        fig, axes = plt.subplots(len(panels), 2, figsize=(11, 2.18*len(panels)+1.15), sharex=True,
                                 sharey="row")
        for i, (key, title) in enumerate(panels):
            for j, task in enumerate("AB"):
                ax = axes[i, j]
                for name, color in COLORS.items():
                    rows = [cells[name, task, budget] for budget in BUDGETS]
                    y = np.array([float(r[key]) for r in rows])
                    if any(int(r["installations"]) != 2120 for r in rows) or not np.isfinite(y).all():
                        raise ValueError(f"Incomplete {name} / {task} / {key}")
                    ax.plot(BUDGETS, y, STYLES[name], marker="o" if name != "D" else "x",
                            ms=3.5, color=color, label=name, lw=1.65)
                ax.grid(axis="y", color="#dee4ed", lw=.75)
                ax.set_xscale("log", base=2)
                ax.set_xticks(BUDGETS, labels=[str(b) for b in BUDGETS], fontsize=8)
                ax.tick_params(axis="both", labelsize=8, length=2)
                ax.spines[["top", "right", "left"]].set_visible(False)
                ax.set_title(title, fontsize=10, loc="left", pad=6)
                if i == len(panels)-1:
                    ax.set_xlabel("Support rows")
        fig.subplots_adjust(left=.09, right=.98, bottom=.065, top=1-.95/fig.get_figheight(),
                            wspace=.10, hspace=.42)
        fig.text(.09, .987, "Task A  /  Same repeat", va="top", weight="bold")
        fig.text(.56, .987, "Task B  /  Next repeat", va="top", weight="bold")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, loc="upper center",
                   frameon=False, bbox_to_anchor=(.50, 1-.33/fig.get_figheight()))
        with (folder / f"validation_{group}.png").open("xb") as stream:
            fig.savefig(stream, format="png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    curves(parser.parse_args().folder)
