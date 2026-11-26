"""Render the sealed results; no computation changes the experimental conditions."""
from pathlib import Path
import json
d=Path(__file__).resolve().parent
j=json.loads((d/'results.json').read_bytes())
names={'v5_constrained':'v5','v6_load_gate_frozen_total':'v6, frozen total','v6_load_gate_plus_continuous_field':'v6 plus continuous field'}
def vals(name,m):
    return [name,format(m['position_total_mean_vector_length_mm'],'.6f'),format(m['position_total_vector_rmse_mm'],'.6f'),
            format(100*m['position_four_sources_same_axis'],'.3f'),format(100*m['position_four_sources_all_XYZ_12_tests'],'.3f'),
            format(100*m['unknown_position_mean_axis_success'],'.3f')]
def row(cols):return '| '+' | '.join(cols)+' |'
lines=['# Frozen synthetic test of the combined world-frame estimator','',
    '427 held-out installations of 41 represented robot types. There are 855,965 distinct observation records. Six nested support budgets yield 5,135,790 query evaluations per method. Records from the same installation include repeated arrivals and load variants. The mixed visibility profiles and support layout follow the existing test protocol at seed 701199. Every branch was frozen before opening this combined test. The incumbent and missing-load estimators have previously been scored on these same held-out installations.','',
    'Each position component must fall within 0.1580035493562464 mm. The four-source axis rate averages XYZ axes. The 12-condition rate requires four sources on all three axes of the same query. Total residual mean and RMS refer to the Euclidean length of the three-dimensional residual.','',
    row(['Support','Method','Mean mm','RMS mm','4 sources / same axis %','All 12 %','Unknown / axis %']),row(['---','---','---:','---:','---:','---:','---:'])]
for b,values in [('all',j['all']['overall']),*j['all']['by_budget'].items()]:
    for key,m in values.items():lines.append(row([b,*vals(names[key],m)]))
lines+=['','The additional field branch used its shared continuous training prior, with the robot-type identifier removed from every field input. It fires only if installation and joint parameters and compliance are observed, its positive mechanical scale is supported, and mass and flange COM are observed for every support group and the individual query group. The missing-mass mechanical branch requires all public mechanical parameters and all mass fields missing. The gates are mutually exclusive.','',
    '1,594,170 query evaluations triggered the unknown field, 832,230 triggered the existing missing-load branch and 2,709,390 triggered neither. For field-eligible queries the total mean fell from 0.763723 to 0.727449 mm. Four-source same-axis success rose from 42.1045% to 44.4965%, and same-query twelve-condition success from 15.0399% to 17.3256%.',
    '', 'Against v6, the combined predictor preserved all three mechanical components and all source and total orientations exactly. The maximum four-source closure discrepancy was 1.85e-6 in the published units. The other 3,541,620 query evaluations reused exactly the historical source results. The historical total sum of squared residuals was checked on all six axes for every installation and budget.','',
    'results.json contains axis results, separate gate-on and gate-off metrics, per-profile results and paired model-cluster bootstrap estimates. lock.json and receipt.json record sealed inputs and completed per-installation outputs. predict_research.py runs the combined public-input estimator without changing the deployed v6 release.']
(d/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
