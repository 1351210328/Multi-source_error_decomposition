"""Reduce the Train-only covariance and regression receipts to a lightweight publication."""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

from scripts.summarize_neural_readiness import test_groups
from src.model_competition.training import record
from src.models.ger_v0.data import digest, json_read
from src.models.ger_v0.train import revision


def test_receipt(log):
    text=log.read_text()
    if not re.search(r"^OK(?: \(skipped=\d+\))?\s*$", text, re.M):
        raise ValueError("Regression run did not close successfully")
    groups=test_groups()
    statuses={}
    for header,tail in re.findall(r"^(test_\w+ \([^)]+\) \.\.\. )(.*?)(?=^test_\w+ \(|^---)",text,re.M|re.S):
        name,cls=re.match(r"(\w+) \((?:tests\.)?(\w+\.\w+)",header).groups()
        statuses[cls+"."+name]=bool(re.search(r"\bok\s*$",tail.strip()))
    for label,keys in groups.items():
        failed=sorted(k for k in keys if not statuses.get(k))
        if failed:
            raise ValueError(f"{label}: {failed}")
    return dict(source_sha256=digest(log),ran=int(re.search(r"^Ran (\d+) tests",text,re.M).group(1)),
                groups={key:len(cases) for key,cases in groups.items()},
                skipped=[k for k,v in statuses.items() if not v],commit=revision())


def summarize(folder, source):
    evidence=json_read(folder/"GP_MODEL_COMPARISON.json")
    catalog=json_read(source/"catalog.json")
    lengths=np.load(source/"length.npy",mmap_mode="r")
    # Some structural clusters contain multiple models. Resolve the selected installation
    # with the same deterministic selection as the independent per-structure audit.
    rng=np.random.default_rng(731)
    sizes={}
    groups=np.array(catalog["structures"])
    for group in evidence["folds"]:
        for cluster in group:
            i=rng.choice(np.flatnonzero(groups==cluster))
            sizes[cluster]=("small","medium","large")[np.searchsorted(evidence["size_thresholds_m"],lengths[i])]
    cells={}
    amplitudes={}
    path=folder/"STRUCTURE_COVARIANCE.csv"
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key=(row["regime"],sizes[row["structure"]],row["view"],row["task"],row["kernel"],row["amplitude"])
            cells.setdefault(key,[]).append([float(row[k]) for k in (
                "marginal_t_mm2","cross_t_mm2","marginal_r_rad2","cross_r_rad2")])
            if (row["regime"]=="held" and row["view"]=="visible" and row["task"]=="A"
                    and row["budget"]=="64"):
                amplitudes.setdefault(key[-2:],[]).append([float(row[k]) for k in ("reference_sd_t","sd_t","sd_r")])
    summary=[]
    for pair,rows in amplitudes.items():
        ref,sd,rot=np.asarray(rows).T
        summary.append(dict(family=pair,structures=len(sd),truth_range_mm=[float(ref.min()),float(ref.max())],
                    predicted_range_mm=[float(sd.min()),float(sd.max())],rmse_mm=float(np.mean((sd-ref)**2)**.5),
                    predicted_rotation_rad=[float(rot.min()),float(rot.max())]))
    return dict(commit=revision(),source=str(path),source_sha256=digest(path),cases=sum(map(len,cells.values())),
                budgets=[8,64,512],folds=evidence["folds"],amplitudes=summary,
                groups=[dict(regime=k[0],size=k[1],view=k[2],task=k[3],family=k[4:],
                             rms_frobenius=np.sqrt(np.mean(np.square(v),axis=0)).tolist(),cases=len(v))
                        for k,v in sorted(cells.items())])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-log",type=Path)
    p.add_argument("--study",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    record(a.output,test_receipt(a.test_log) if a.test_log else summarize(a.study,a.source))
