"""Construct same-support measured development benchmarks and cite the historical paper tables."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUDGETS = (8, 16, 32, 64)
SEEDS = (17, 29, 41, 53, 67)
AXES = {
    'UR5': [0.1911, 0.1953, 0.1735],
    'R2700': [0.3780, 0.4878, 0.3279],
    'R3100': [0.1483, 0.1104, 0.1101],
    'R3330': [0.1412, 0.1999, 0.1125],
}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    runs = ROOT / 'evaluation/v003/runs'
    files = ROOT / 'evaluation/v001'
    partition = files / 'manifest.json'
    groups = json.loads(partition.read_text())['robots']
    paper = next((ROOT / 'sources/04_第一篇论文资料').glob('*.docx'))
    table_text = files / 'paper_extracted.txt'
    text = table_text.read_text().splitlines()
    records = []
    history = {}
    for robot, axes in AXES.items():
        line_numbers = [141, 145, 149] if robot == 'UR5' else [234] * 3
        assert all(f'{value:.4f}' in text[i-1] for value,i in zip(axes, line_numbers))
        history[robot] = {
            'xyz_table_mean_mm': axes, 'macro_mean_mm': sum(axes) / 3,
            'working_110pct_marker_mm': 1.10 * sum(axes) / 3,
            'table': 3 if robot == 'UR5' else 7,
            'row': 'mean, proposed GTPN, xyz' if robot == 'UR5' else 'Prediction Residual(mm), xyz',
            'extracted_line_numbers': sorted(set(line_numbers)),
        }
        pool = groups[robot]
        for n in BUDGETS:
            for s in SEEDS:
                folder = runs / (f'gtpn_{n}_seed_{s}' if robot == 'UR5' else f'gtpn_{robot}_{n}_seed_{s}')
                config = json.loads((folder/'config.json').read_text())
                ids = pool['partitions']['development']
                assert config['support_ids'] == pool['support_order'][str(s)][:n]
                pred_file = folder / 'development.npz'
                report = folder / 'finished.json'
                with np.load(pred_file) as values:
                    assert list(values['ids']) == config['development_ids'] == ids
                    mae = np.abs(values['pred'] - values['truth']).mean(0)
                reported = json.loads(report.read_text())['development']
                np.testing.assert_allclose(mae, reported['mae_xyz'], atol=1e-9, rtol=0.)
                records.append(dict(robot=robot,budget=n,support_seed=s,initialization_seed=s,
                                    mae_xyz_mm=mae.tolist(),macro_mae_mm=float(mae.mean()),
                                    predictions=str(pred_file.relative_to(ROOT)),predictions_sha256=digest(pred_file),
                                    finished=str(report.relative_to(ROOT)),finished_sha256=digest(report)))
    out = dict(split='development',metric='mean(abs(pred-truth), axis=(rows,XYZ)), mm',
               method='One independently fitted 300-epoch GTPN per matching support draw, same seed for weight initialization.',
               manifest_sha256=digest(partition), baseline_records=records, historical_reference=history,
               paper={'file':str(paper.relative_to(ROOT)),'sha256':digest(paper),'extracted':str(table_text.relative_to(ROOT)),
                      'historical_comparability':'The article describes axis means; the D-H check supports mean absolute residual magnitudes. Neither its original record allocation nor its reduction code was recovered.',
                      'evidence':'evaluation/v006/logs/paper_mean_audit.json'})
    path = HERE/'selection_references.json'
    path.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    for r in AXES:
        print(r, [round(x['macro_mae_mm'],5) for x in records if x['robot']==r and x['budget']==64])
if __name__=='__main__':
    main()
