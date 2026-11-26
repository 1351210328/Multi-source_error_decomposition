"""Pre-register this one never-trained FANUC model and six independently seeded installs."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parent
key = 'fanuc_m800_60_20b'
entry = 'Fanuc/m800_60_20b/m800_60_20b.usd'

def fingerprint(*v):
    return hashlib.sha256('/'.join(['M800-world-external-original-law-20261121-v1',*map(str,v)]).encode()).hexdigest()

def freeze(path, doc):
    data = (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()
    if path.exists() and path.read_bytes()!=data:
        raise ValueError('Changed external preregistration: '+str(path))
    if not path.exists():
        path.write_bytes(data)

def main():
    reg=json.loads((R/'generation/native/registry.json').read_bytes())['models']
    main_models={a['key']:a for a in reg}
    assert len(main_models)==43 and key not in main_models and all('m800' not in a for a in main_models)
    legacy=json.loads(next((R.parent/'sources').rglob('asset_inventory.json')).read_bytes())['assets']
    item=next(a for a in legacy if a['asset_relative_path']==entry)
    assert item['asset_sha256']=='e63771ffed1bfe68b3f33c595a58fa0b4cde3afa46e0f0cd4f17aa98896c8c00'
    flange=next(x for x in item['tcp_candidates'] if x['path'].endswith('/J6_link/flange') and x['terminal_body_descendant'])
    analogue=main_models['fanuc_m710ic50']
    assert analogue['reference_payload_kg']==50 and analogue['synthetic_error_policy']['model_mean_error_target_mm']==6.0
    spec=dict(key=key,label='FANUC M-800/60-20B',brand='Fanuc',family='fanuc_m800_precision',asset_relative_path=entry,reference_payload_kg=60,size_band='large',
        payload_reference_source='https://www.fanuc.co.jp/en/product/catalog/pdf/robot/RM-800%28C%29-01.pdf',asset_sha256=item['asset_sha256'],
        arm_joint_names=item['arm_joint_names'],arm_joint_paths=[j['path'] for j in item['arm_chain']],base_body_path=item['base_body_path'],last_arm_body_path=item['last_arm_body_path'],
        tcp_definition={'type':'authored_prim','asset_definition':flange['path'],'last_body_to_tcp_matrix_m':flange['last_body_to_tcp_matrix_m']},
        synthetic_error_policy={'model_mean_error_target_mm':6.0,'scene_target_factor_range':[0.8,1.2],'repeat_noise_principal_std_bounds_mm':[0.005,0.020],
        'analogue':'FANUC M-710iC/50 (50 kg, historical large model centered at 6.0 mm); M-710iC/70 historical center 6.000002 mm. This is a synthetic error assumption, independent of manufacturer repeatability.'})
    freeze(H/'native/registry.json',{'models':[spec]})
    rows=[]
    for i in range(6):
        sid='m800_ext_'+fingerprint('installation',i)[:24]
        rec=dict(scene_id=sid,physical_instance_id=sid,parent_fixed_scene_id=sid,model=key,model_key=key,instance_index=i,role='supplement_test_only',activation='after-main-training-and-studies',evaluation_splits={'role':'supplement_test_only'},physical_spec_sha256=fingerprint('spec',i))
        rec.update({n+'_seed':int(fingerprint(n,i)[:15],16) for n in ('scene','noise','repeat','target')})
        rows.append(rec)
    plan=''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows).encode()
    if (H/'plan.jsonl').exists() and (H/'plan.jsonl').read_bytes()!=plan:raise RuntimeError('Plan changed')
    if not (H/'plan.jsonl').exists():(H/'plan.jsonl').write_bytes(plan)
    north=json.loads((R/'protocol/design.json').read_bytes())
    assert north['primary']['budgets']==[8,16,32,64,128,256]
    freeze(H/'DESIGN.json',dict(version='external-one-new-product-M800-world-frame-v1',
        model=key,main_plan='43 registered models; 37 fitted and 6 completely held out; this external test is separate from both populations',
        assets_sha=item['asset_sha256'],main_plan_sha256=hashlib.sha256((R/'generation/plan.jsonl').read_bytes()).hexdigest(),plan_sha256=hashlib.sha256(plan).hexdigest(),
        admission='Seven rigid bodies and enabled metal-link collision meshes, first-party rated 60 kg, manufacturer gives 2040 mm reach. Use checked fixed world datum and authored USD ranges. J3 individual authored range is about 217 degrees; the product data sheet states a 340 degree overall range.',
        output_profile='position_only (same physical ROI and independent pose groups for support/query)',budgets=north['primary']['budgets'],tolerance_mm=0.158004,
        poses=200,masses_kg=[0,6,15,24,30],repeat_bounds=[1,3],installations=6,scene_ids=[r['scene_id'] for r in rows],
        fixed_synthetic_policy=spec['synthetic_error_policy'],world_error_law='Same main-source gauge and original support-dependent field law as main held-out installations. Distinct deterministic seeds, native Jacobian, static compliance and geometry.',
        native_gate='Authenticated actual engine articulation, six ordered DOFs, cooked hulls for all seven assets, gravity and difference Jacobian, 24 native all-link kinematics comparisons, full locked data replay and per-configuration collision gate. Qualification/recorded data failures retain engineering evidence only.',
        activation_receipts=['training/COMPLETE.json','studies/receipt.json'],prediction='Release checkpoint SHA-256 must match completed main training; use exact main pipeline training.bridge.{make_scene,subsets,episode} and training.model.predict(refine=True); compare frozen baseline closure. All records queried exactly once at every support budget. No selection by these scores.',
        metrics='Four position-source axis hit fractions ±0.158004 mm; source vector RMS; total position and attitude RMS against conditional sum of sources and noisy observed totals, with final attitude rotation-vector residual consistent with main protocol; additionally orientation geodesic error; report each scene, each budget, pooled counts and install-balanced values.',
        field_labels='Install translation, effective joint offsets, payload response, unknown-field mean; same-world attitude in degrees; expected total excludes independent repeat draw.'))
    print('Frozen six installation IDs '+hashlib.sha256(plan).hexdigest())

if __name__=='__main__':main()
