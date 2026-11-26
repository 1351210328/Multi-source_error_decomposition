"""Report complete paired E2 parent cohorts without exposing test labels to training or development."""
import csv,collections,hashlib,json,os,sys,time,traceback
from pathlib import Path
import numpy as np
prod=Path(__file__).resolve().parents[1];e2=prod/'e2_v1';strict=prod/'strict_v1'
sys.path.insert(0,str(prod));from fast_scene import ensure_cache,load_scene
def rd(f):return json.loads(f.read_text())
def put(f,data):
    tmp=f.with_name(f'.{f.name}.tmp');tmp.write_text(data);os.replace(tmp,f)
protocol=rd(e2/'plans/parents.json');mapping={r['key']:(split,r) for split,rows in protocol['parents'].items() for r in rows}
rows=[json.loads(line) for line in (e2/'plans/scenes.jsonl').read_text().splitlines()]
failed={}
def verify(row):
    fid=row['physical_instance_id'];parent=row['paired_parent_id']
    split,original=mapping[parent]
    if split!=row['evaluation_splits']['seen_model_scene_holdout'] or split not in ('test','development'):raise ValueError('Parent partition mismatch')
    rec=rd(e2/'receipts'/(fid+'.json'));base=rd(strict/'receipts'/(parent+'.json'));cfg=rd(e2/'scenes'/(fid+'.json'));old=rd(strict/'scenes'/(parent+'.json'))
    if base['dataset']['sha256']!=row['paired_parent_sha256'] or row['parent_fixed_scene_id']!=base['plan']['parent_fixed_scene_id']:raise ValueError('Paired source fingerprint changed')
    for k in ('installation_translation_scene_mm','installation_euler_scene_deg','joint_offset_deg','joint_compliance_rad_per_nm','repeat_counts_per_pose','nominal_base_position_scene_mm','nominal_base_quaternion_wxyz'):
        if not np.allclose(cfg[k],old[k],rtol=0,atol=1e-12):raise ValueError('Changed control covariate '+k)
    if cfg['unknown_field']!=old['unknown_field'] or cfg['noise_seed']!=old['noise_seed'] or cfg['repeat_seed']!=old['repeat_seed']:raise ValueError('Random effects changed')
    if cfg['payload_com_flange_mm']!=row['e2_com_flange_mm'] or cfg['e2_alpha']!=row['e2_alpha']:raise ValueError('Intervention metadata differs')
    def columns(path):
        with path.open() as fp:
            for r in csv.DictReader(fp):
                yield tuple(r[k] for k in ('pose_id','repeat_id','payload_mass_kg')),np.array([float(r[f'joint_angle_ideal_{i}_deg']) for i in range(1,7)]),np.array([float(r[f'payload_com_{a}_mm']) for a in 'xyz'])
    for (a,qa,ca),(b,qb,cb) in zip(columns(e2/rec['dataset']['csv']),columns(strict/base['dataset']['csv']),strict=True):
        if a!=b or not np.allclose(qa,qb,rtol=0,atol=1e-8) or not np.array_equal(ca,row['e2_com_flange_mm']):raise ValueError('Parent command, mass, repeat pairing or intervention COM differs')
    ensure_cache(fid,e2)
    if split=='development':
        sample=load_scene(fid,'actual_base',root=e2).sample_task(16,4,2222,1,'position_only')
        if len(sample['inputs']['support'])!=16:raise ValueError('Development data adapter failed')
    return dict(id=fid,parent=parent,parent_fixed_scene_id=row['parent_fixed_scene_id'],model=row['model_key'],brand=row['brand'],
      split=split,mechanism=row['mechanism'],com_flange_mm=row['e2_com_flange_mm'],alpha=row['e2_alpha'],tau_reference_nm=cfg['e2_tau_ref_nm'],
      source_sha256=rec['dataset']['sha256'],rows=rec['dataset']['rows'],native_replay=rec['verification']['native_replay'])
valid={}
while True:
    for row in rows:
        fid=row['physical_instance_id']
        if fid in valid or fid in failed or not (e2/'receipts'/(fid+'.json')).exists():continue
        try:valid[fid]=verify(row)
        except Exception as error:failed[fid]=repr(error);traceback.print_exc()
    grouped=collections.defaultdict(list)
    for rec in valid.values():grouped[rec['parent']].append(rec)
    complete={split:[dict(paired_parent_id=parent,parent_fixed_scene_id=info['parent_fixed_scene_id'],model=info['model'],brand=info['brand'],baseline_root='production/strict_v1',
        baseline_sha256=info['baseline_csv_sha256'],interventions=sorted(grouped[parent],key=lambda x:x['mechanism'])) for parent,(role,info) in mapping.items()
        if role==split and {x['mechanism'] for x in grouped[parent]}=={'com_shift','nonlinear_compliance','joint_intervention'}] for split in ('development','test')}
    for split,path in [('development','development_paired.jsonl'),('test','test_locked_paired.jsonl')]:
        put(e2/path,''.join(json.dumps(r,separators=(',',':'))+'\n' for r in complete[split]))
    errors={p.stem:rd(p).get('error') for p in (e2/'errors').glob('*.json')}
    summary=dict(planned_scenes=len(rows),accepted_variants=len(valid),accepted_rows=sum(r['rows'] for r in valid.values()),
      complete_development_parents=len(complete['development']),complete_locked_test_parents=len(complete['test']),rejected_physics=errors,rejected_adapter=failed,
      role='no train or calibration parents; test index for final evaluation only. Incomplete triplets excluded.')
    put(e2/'validation_summary.json',json.dumps(summary,indent=2))
    if len(valid)+len(failed)+len(errors)>=len(rows):break
    time.sleep(6)
