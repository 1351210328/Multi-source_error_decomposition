"""Bind both same-corpus neural comparators to the study-wide candidate selection."""
from pathlib import Path
from hashlib import sha256
import json
import re

ROOT=Path(__file__).resolve().parents[2]
SELECTION=ROOT/'experiments/final_protocol_v1/selected.json'

def expected_controls(candidate):
    match=re.fullmatch(r'(strict_growth_(?:1200|2500)|strict_standard)_v\d{3}_s\d+',candidate)
    if match is None:
        raise ValueError('Selected run does not have a registered training scale')
    return {label:f'{match.group(1)}_{label}_s17' for label in ('set_total','set_parts')}

def bind(candidate, main_proof, verify, formal):
    names=expected_controls(candidate)
    spec=None
    if formal:
        raw=SELECTION.read_bytes()
        spec=json.loads(raw)
        expected_checkpoint=(ROOT/'runs'/candidate/'best.pt').resolve()
        if (spec['run']!=candidate or Path(spec['checkpoint']).resolve()!=expected_checkpoint or
            spec['matched_baselines']!=names or spec['audit']!=main_proof):
            raise ValueError('Candidate or matched comparators differ from the study-wide selection')
    main_config=json.loads((ROOT/'runs'/candidate/'config.json').read_text())
    proofs={}
    for label,name in names.items():
        run=ROOT/'runs'/name
        cfg=json.loads((run/'config.json').read_text())
        proof=verify(run)
        if (proof['cohort_sha256']!=main_proof['cohort_sha256'] or
            cfg['cohort_sha256']!=main_config['cohort_sha256'] or
            any(cfg['arguments'][k]!=main_config['arguments'][k] for k in ('steps','queries')) or
            cfg['model_kwargs']['total_only']!=(label=='set_total')):
            raise ValueError('Mismatched baseline identity or virtual training budget: '+name)
        if sha256((run/'best.pt').read_bytes()).hexdigest()!=proof['weights_sha256']['best.pt']:
            raise ValueError('Control checkpoint differs from its training audit: '+name)
        if formal and spec['baseline_audits'][label]!=proof:
            raise ValueError('Control differs from its frozen selection audit: '+name)
        proofs[label]=proof
    return {'names':names,'audit':proofs,'selection_sha256':sha256(raw).hexdigest() if formal else None}
