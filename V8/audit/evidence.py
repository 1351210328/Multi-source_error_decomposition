"""Collect numerical tables and material needed to audit the run without copying the simulation corpus."""
from pathlib import Path
import json,tarfile,os
H=Path(__file__).resolve().parents[1]
def collect():
    patterns=['README.md','RESULTS.md','protocol/*','generation/*VERIFIED.json','generation/COMPLETE.json','generation/native_validation_summary.json','training/RESULTS.md','training/TRAINING.md','training/COMPLETE.json','training/pipeline.log','training/ledger/*.json','training/evaluation/*/results.json','training/release.json','training/training_protocol.json','real/manifest.json','real/results/by_cell.csv','real/results/COMPLETE.json','benchmarks/RESULTS.json','release/isolated_replay.json','audit/independence.json']
    for name in ('studies','external_m800','challenges'):
        for pat in ('*.md','*.csv','COMPLETE.json','SCORE_DESIGN.json','SCORING_LOCK.json','PANEL_AUDIT.json','INDEPENDENT_AUDIT.json','CLUSTER_INTERVALS.json','ACTIVE_EXAMPLES.json'):
            patterns.append(name+'/'+pat)
    paths=sorted({p for pattern in patterns for p in H.glob(pattern) if p.is_file()})
    target=H/'release/experimental_records.tar.gz'
    temp=target.with_suffix('.tmp')
    with tarfile.open(temp,'w:gz') as t:
        for path in paths:t.add(path,'V8/'+path.relative_to(H).as_posix(),recursive=False)
    os.replace(temp,target)
    return target.relative_to(H).as_posix()

