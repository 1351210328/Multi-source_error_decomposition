"""Conjunctive checks over the actual bounded candidate, never a production dispatch."""
import csv
from pathlib import Path
import re

from geometry import DOCS
from geu_v5.tasks import BUDGETS


def validate(root):
    def rows(file):
        with (root/file).open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    models={"UR5e","M-710iC/50","R-2000iC/165F"}
    observed=rows("candidate_observation_hashes.csv")
    accepted={(r["model"],int(r["slot"])):r for r in observed}
    required={(m,j) for m in models for j in range(4)}
    if set(accepted)!=required or len(observed)!=12 or any(
            [int(r[x]) for x in ("configurations","conditions","observations")]!=[400,2400,7200]
            or not all(re.fullmatch("[0-9a-f]{64}",r[k]) for k in
                       ("configuration_sha256","G_f64le_sha256","E_f64le_sha256","R_f64le_sha256","total_f64le_sha256"))
            for r in observed):
        raise ValueError("Incomplete three-model bounded candidate evidence")
    support=rows("same_field_support_query_fixture.csv")
    expect={(m,j,f,s,b) for m,j in required for f in (0,1)
            for s in ("R1","R2","R3") for b in BUDGETS}
    covered={(r["model"],int(r["slot"]),int(r["fold"]),r["strategy"],int(r["budget"])) for r in support}
    if len(support)!=len(expect) or covered!=expect or any(
          r["shared_full_field_sha256"]!=accepted[(r["model"],int(r["slot"]))]["R_f64le_sha256"]
          or r["overlap_configs"]!="0" or any(r[k]!="True" for k in ("same_load_field","nested","hidden_fields_checked"))
          or r["status"]!="PASS" for r in support):
        raise ValueError("Experiment A evidence incomplete or inconsistent")
    for name,expected_count in (("ard_axis_metrics.csv",906),("kernel_conditioning_metrics.csv",36),
                                ("elastic_solver_metrics.csv",120)):
        results=rows(name)
        if len(results)!=expected_count or any(r["status"]!="PASS" for r in results):
            raise ValueError(f"Incomplete or failed numerical results: {name}")
    audit=rows("asset_measurement_summary.csv")
    if len(audit)!=79 or len({r["signature"] for r in audit})!=79 or len({r["structure"] for r in audit})!=71:
        raise ValueError("Changed asset population")

