"""Replay the V8 frozen support/query cells with the total-only candidate."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from V8.real import tasks
from V8.real.evaluate import metrics
from V8.training.public_api import adapt, released
from V9.real.universal import EXPERTS, predict_packed


def init():
    global net, manifest
    torch.set_num_threads(1)
    net = released()
    manifest = json.loads((tasks.H / 'manifest.json').read_bytes())


def check_cell(key, public, support, query, truth, group, keep, pair):
    assert manifest['cases'][key]['case_sha'] == tasks.fingerprint(public, support, query, truth)
    path = tasks.H / 'results' / 'cells' / (key + '.npz')
    with np.load(path) as v8:
        for field, expected in (('support', support), ('query', query), ('truth', truth),
                                ('group', group), ('scored', keep)):
            assert np.array_equal(v8[field], expected), (key, field)
        return metrics(v8['total'][:, :3] - truth, group, keep, pair), tasks.sha(path)


def one(case):
    site, budget, seed, mode = case
    key = tasks.key(*case)
    public, truth, support, query, group, keep, pair = tasks.project(*case)
    baseline, baseline_sha = check_cell(key, public, support, query, truth, group, keep, pair)
    packed = adapt(public)
    answer = predict_packed(net, packed)
    candidate = answer['position'].numpy()
    assert candidate.shape == truth.shape and np.isfinite(candidate).all()
    assert all(w > 0 for w in answer['weights'].values()) and np.isclose(sum(answer['weights'].values()), 1)
    experts = dict(zip(EXPERTS, answer['expert_predictions'].numpy()))
    results = {expert: metrics(value - truth, group, keep, pair) for expert, value in experts.items()}
    constant = np.median(packed['observed'][:, :3].numpy(), axis=0)
    row = dict(site=site, budget=budget, seed=seed, mode=mode, key=key, scored=int(keep.sum()),
               queries=len(query), baseline=baseline, candidate=metrics(candidate - truth, group, keep, pair),
               support_median=metrics(constant - truth, group, keep, pair),
               experts=results, weights=answer['weights'], support_pose_count=answer['support_pose_count'],
               weight_fit=answer['weight_fit'],
               support_fold_mae_mm=answer['support_fold_mae_mm'], v8_cell_sha256=baseline_sha)
    return row, candidate


def aggregate(rows):
    by = defaultdict(list)
    for row in rows:
        by[row['site'], row['budget'], row['mode']].append(row)
    summary = []
    for (site, budget, mode), seeds in by.items():
        assert len(seeds) == len(tasks.SEEDS)
        v8, v9 = (float(np.mean([r[algorithm]['mae'] for r in seeds]))
                  for algorithm in ('baseline', 'candidate'))
        median_error = float(np.mean([r['support_median']['mae'] for r in seeds]))
        result = dict(site=site, budget=budget, mode=mode, scored=sum(r['scored'] for r in seeds),
                      v8_mae_mm=v8, v9_mae_mm=v9, v9_to_v8_mae=v9 / v8,
                      support_median_mae_mm=median_error, v8_to_support_median_mae=v8 / median_error,
                      v9_to_support_median_mae=v9 / median_error,
                      improved_draws=sum(r['candidate']['mae'] < r['baseline']['mae'] for r in seeds))
        for expert in EXPERTS:
            result[expert + '_mae_mm'] = float(np.mean([r['experts'][expert]['mae'] for r in seeds]))
            result[expert + '_mean_weight'] = float(np.mean([r['weights'][expert] for r in seeds]))
        for algorithm in ('baseline', 'candidate'):
            result[algorithm + '_p95_vector_mm'] = float(np.mean([r[algorithm]['v_p95'] for r in seeds]))
            result[algorithm + '_vector_rms_mm'] = float(np.sqrt(np.mean([r[algorithm]['v_rmse']**2 for r in seeds])))
        summary.append(result)
    return summary


def comparison(records):
    by = defaultdict(list)
    for row in records:
        arm = 'KR300' if row['site'].startswith('W') else row['site']
        by[arm].append(row)
    by_model = {arm: float(np.mean([r['v9_to_v8_mae'] for r in cells])) for arm, cells in by.items()}
    normalized = {}
    for algorithm in ('v8', 'v9'):
        key = algorithm + '_to_support_median_mae'
        estimates = {arm: float(np.mean([row[key] for row in cells])) for arm, cells in by.items()}
        values = list(estimates.values())
        normalized[algorithm] = dict(by_model=estimates, equal_model_mean=float(np.mean(values)),
                                     worst_model=max(values), between_model_sd=float(np.std(values)),
                                     worst_station=max(r[key] for r in records))
    return dict(arm_equal_mean_mae_ratio=float(np.mean(list(by_model.values()))),
                worst_arm_mae_ratio=max(by_model.values()), model_mae_ratios=by_model,
                worst_station_mae_ratio=max(r['v9_to_v8_mae'] for r in records),
                relative_to_support_median=normalized,
                absolute_station_mae_gap_mm={field: max(r[field] for r in records) - min(r[field] for r in records)
                                             for field in ('v8_mae_mm', 'v9_mae_mm')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = tasks.cases()
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        storage = list(pool.map(one, cases))
    rows = [row for row, _ in storage]
    assert len(rows) == 240 and sum(r['queries'] for r in rows) == 379640
    summary = aggregate(rows)
    path = args.output / 'by_cell.csv'
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)
    with (args.output / 'cases.json').open('w') as f:
        json.dump(rows, f, indent=1, allow_nan=False)
    np.savez_compressed(args.output / 'predictions.npz', **{r['key']: a for r, a in storage})
    primary = [row for row in summary if row['mode'] in ('local', 'local_known')]
    report = dict(cases=len(rows), scored=sum(r['scored'] for r in rows),
                  weight_fit_counts=dict(Counter(r['weight_fit'] for r in rows)),
                  primary_budget_comparison={str(b): comparison([r for r in primary if r['budget'] == b])
                                             for b in tasks.BUDGETS},
                  all_primary_budgets=comparison(primary),
                  source_sha256=tasks.sha(Path(__file__).with_name('universal.py')),
                  v8_manifest_sha256=tasks.sha(tasks.H / 'manifest.json'))
    with (args.output / 'summary.json').open('w') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
