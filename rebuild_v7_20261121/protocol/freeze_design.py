"""Freeze related new-simulation evaluation rules before training or scoring."""
from pathlib import Path
import json,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MODELS=sorted(x.stem for x in (ROOT/'experiments/world_sources_v4/data/physical/standard/models').glob('*.json'))
UNSEEN=['denso_cobotta_pro900','fanuc_m900ib280','fanuc_m900ib400l','kawasaki_rs013n','ur30','yaskawa_nhc12']
assert len(MODELS)==43 and set(UNSEEN)<=set(MODELS)
DOC={
 'version':'new-world-axial-gauge-20261121','canonical_sources':['install_translation','joint_equivalent_offsets','payload_compliance','unknown_position'],
 'keep_old_release':'snapshots/V7_adopted_20261121 (independent copy). Original V7 metrics belong to the old generator.',
 'nominal_coordinates':'fixed workstation world with known command reference and gravity; nominal robot base identity is acceptable where specified. One work area only.',
 'gauge':'Only a mount turn about the actual first nominal joint line is admitted in generation, added to joint 1 before any switching/observation. No learnable mount angle, half-hidden auxiliary label, or installation attitude error. Other tilts are excluded by design. Installation label is a world translation with no orientation contribution.',
 'dataset':{'types_total':MODELS,'unseen':UNSEEN,'seen':sorted(set(MODELS)-set(UNSEEN)), 'installs_per_model':100,
 'seen_roles_per_model':{'train':70,'development':10,'calibration':10,'test':10},'unseen_role':'new_model_test_only','row_policy':'Every physical row assigned to its installation role. During inference at each budget, two complementary pose-disjoint support/query folds exhaust the recorded rows.'},
 'primary':{'position_tolerance_mm':.158004,'required_fraction':.70,'units':'independent world XYZ source coordinates pooled across all four sources and six support budgets','budgets':[8,16,32,64,128,256],'heldouts_used_for_selection':False,
 'report':['total three-dimensional position mean residual length/RMS','rotation residual rotation vector and units','four-source absolute RMS and hit rate','per model and input visibility','closed sum','baseline versus final for frozen total']},
 'pair':{'population':'first two installations ordered by fixed scene ID within each model in its proper final test split; all sources and budgets on same installations; no development of model on panel',
 'source_off':['installation translation zero','all six joint offsets zero including effective J1','all six compliances zero with masses unchanged','conditional unknown position field mean zero with residual repeat draw preserved'],
 'labels':'compute Shapley again from masked native coalition states; interactions can change other source attributions; compare against the changed truth source-by-source',
 'supports':'same real row IDs, seed, load conditions, input masks and repeat residual in both arms; change public optional physical parameters only when observed, and support measured outputs appropriately',
 'report':['four by four predicted response vector RMS','four by four truth response vector RMS','four by four paired response prediction error RMS','changed-source relative response error versus zero-response predictor and signed projection','query totals and closure','results by profile and support budget']},
 'factorial':{'factor_A':'seen-model held-out installation vs never-trained named model','factor_B':'original bounded field vs independent trigonometric pose/load field','control':'same installed mechanics, poses, loads, repeats, support IDs, noise residuals and masks within each law pair. Match the alternative mean-field per-axis RMS via a generator-side scale; never pass true scales to inference.',
 'aggregation':'report row-pooled and equally weighted per model; geometry comparison is between groups of models; report each named unseen model. Constant field amplitude by within-scene matching does not equalize every difference in arm scale.'},
 'real':'Use V7 historic real protocol, same dataset-local axes, same workspace support/query, no source truth claims. New from-scratch predictor to be checked explicitly.',
 'allowed_data':'Training and fitting priors on new train installations only; validation selection confined to development, finite known budgets, ordinary CAD/parameters supplied in deployment allowed. Source IDs, row IDs, robot identity tags and truth hidden at inference; missing fields explicitly masked. Measured support orientation optional; commands and nominal TCP position and rotation mandatory.',
 'requested_deliverables':'logs, frozen train/eval manifests, code & checkpoint checksums, mathematical derivation, simulation/real tables, F1/F2 study reports. No new plots of real support budget curves in this run.'}
def main():
    p=HERE/'design.json'
    if p.exists() and json.loads(p.read_text())!=DOC:raise RuntimeError('Design already frozen')
    p.write_text(json.dumps(DOC,indent=2)+'\n')
    print(hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':main()

