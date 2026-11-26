"""Readable summary for all four completed trials; counts for the selected and strongest fit are raw-verified."""
from pathlib import Path
import json
d=Path(__file__).resolve().parent
r=json.loads((d/'selection.json').read_bytes());v=json.loads((d/'exact_development.json').read_bytes())
b=r['incumbent']['all'];labs=('pair_401','pair_1301','mixture_401','mixture_1301')
lines=['# Four full-training source-marginal experiments','',
'With 433 development installations and all six support budgets, the strongest new decision head did not improve the frozen v6 incumbent. Each of the four models saw all 6,024,995 training records in each of 16 epochs. The acceptance interval was exactly ±0.158004 mm per source world coordinate. This experiment opened only training and development query labels.','',
'| Fit | Best checkpoint | Development pooled success |','|---|---|---:|']
for s in labs:
    key=min((k for k in r['candidates'] if k.startswith(s)),key=lambda k:-r['candidates'][k]['all']['hits'])
    lines.append(f"| {s} | {key} | {r['candidates'][key]['all']['pooled']:.5%} |")
lines+=['','The table used the registered training cache precision for comparing all 36 snapshots and margins. The following counts independently use the original float64 simulator targets.','',
    '| Frozen model | Hits | Trials | Overall | Installation | Joint | Payload | Unknown |','|---|---:|---:|---:|---:|---:|---:|---:|']
for label,k in [('Released v6','incumbent'),('Strongest trained pair head','best_fitted')]:
    z=v[k]['all'];lines+=['| '+' | '.join([label,f"{z['hits']:,}",f"{z['trials']:,}",f"{z['pooled']:.6%}",*[f"{rate:.4%}" for rate in z['source_hits']]])+' |']
lines+=['','| Available-support records | v6 | Strongest trained candidate |','|---:|---:|---:|']
for k,z in v['selected']['by_budget'].items():lines.append(f"| {k} | {z['pooled']:.5%} | {v['best_fitted']['by_budget'][k]['pooled']:.5%} |")
lines+=['','| Prespecified input visibility condition | v6 | Strongest trained candidate |','|---|---:|---:|']
for k,z in v['selected']['by_profile'].items():lines.append(f"| {k} | {z['pooled']:.5%} | {v['best_fitted']['by_profile'][k]['pooled']:.5%} |")
lines+=['','The strongest fitted decision improved payload-coordinate success slightly, with losses for installation, joint and unknown position sources. All 36 new snapshot/margin variants scored below v6. Both 128- and 256-support subsets can exceed 70% individually; the registered 70% criterion uses all six support budgets.','',
'head/release/best.pt is byte-identical to the previous v6 checkpoint. research_candidate/best.pt and its adjacent code directory load the actual strongest fitted model, including its selected margin. exact_development.json includes exact counts and the maximum registered source-coordinate change on every protected coordinate (zero). selection.json includes results for every candidate, budget and input profile. Neither of these new heads was used to select a model on an independent test or adopted for deployment.']
(d/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
