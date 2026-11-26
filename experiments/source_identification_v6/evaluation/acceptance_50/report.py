"""Human-readable integer acceptance report; generated from the raw replay receipts."""
from pathlib import Path
import json
h=Path(__file__).resolve().parent;s=json.loads((h/'results.json').read_bytes())
numbers=s['thresholds'];sources=('installation','joint','payload','unknown');lines=['# Frozen v6 source-coordinate acceptance test','',
'Each trial is one of four simulated mean-position sources on one of the three world axes, for a fixed query and support budget. The criterion pools all such trials with equal weight. A query can have one correct source and another outside the tolerance.','',
f"{s['installations']} held-out installations, {s['robot_models_in_test']} robot types, {s['distinct_rows']:,} distinct physical records and {s['query_budget_pairs']:,} record–budget combinations.",'']
for v in numbers:
    level=v['threshold_mm'];d=v['pooled'];lines+=['## Absolute error at most '+repr(level)+' mm','',f"Overall {d['hits']:,} / {d['trials']:,} = {d['fraction']:.8%}.",'',
      '| Support observations | Hits | All source-axis trials | Percent | Installation hits | Joint hits | Payload hits | Unknown hits | Trials per source |',
      '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n,x in v['by_budget'].items():
        pp=x['pooled'];by=x['by_source']
        lines.append('| '+' | '.join([n,f"{pp['hits']:,}",f"{pp['trials']:,}",f"{100*pp['fraction']:.6f}"]+[f"{by[k]['hits']:,}" for k in sources]+[f"{by['unknown']['trials']:,}"])+' |')
    lines+=['','| Source | Hits | Trials | Percent |','|---|---:|---:|---:|']
    for k,r in v['by_source'].items():lines.append(f"| {k} | {r['hits']:,} | {r['trials']:,} | {100*r['fraction']:.6f} |")
    lines.append('')
lines+=[f"Increasing the threshold added {s['incremental_hits']:,} accepted scalar predictions. Fresh inference matched each of the {s['verified_prior_strict_cells']:,} historical strict source–axis–budget–installation counts. Results below 50% for a particular source, and simultaneous success of several components, are separate statistics.",'',
'The model and support/query conventions are those of the original 427-installation test. Source truths are synthetic conditional means. Each record appears six times because each support budget is re-evaluated on the same held query. Protocol, per-installation digests and unrounded numerator/denominator tables are in protocol.json, receipt.json and results.json.']
(h/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
