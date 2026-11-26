"""Load a verified physics task in its scene or actual-base coordinate frame."""
from copy import deepcopy
import csv
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
import numpy as np

ROOT=Path(__file__).resolve().parent
if ROOT.name.startswith(('v011_','v012_')):ROOT=ROOT.parent
NAMES=('installation','joint','payload','unknown')
SCREW=('joint_axes_at_zero','joint_origins_at_zero_mm','nominal_tcp_at_zero_position_mm','nominal_tcp_at_zero_wxyz')

def _stamp(path):
    stat=path.stat()
    return (str(path),stat.st_size,stat.st_mtime_ns)

@lru_cache(maxsize=128)
def _json(stamp):
    return json.loads(Path(stamp[0]).read_text())

def _read(path):
    return _json(_stamp(path))

@lru_cache(maxsize=32)
def _csv_rows(stamp,checksum):
    blob=Path(stamp[0]).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=checksum:raise ValueError("CSV SHA256 differs from physical receipt")
    rows=[]
    for r in csv.DictReader(io.StringIO(blob.decode("ascii"))):
        angles=tuple(float(r[f"joint_angle_ideal_{j}_deg"]) for j in range(1,7))
        rows.append((r["sample_id"],r["pose_id"],int(r["repeat_id"])-1,r["robot_model"],angles))
    return rows

@lru_cache(maxsize=32)
def _npz(stamp,sha256,scene,source_hash):
    blob=Path(stamp[0]).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=sha256:raise ValueError("Base NPZ SHA256 mismatch")
    with np.load(io.BytesIO(blob),allow_pickle=False) as opened:
        a={k:opened[k] for k in opened.files}
    if (str(a["physical_id"])!=scene or str(a["scene_csv_sha256"])!=source_hash or
        str(a["schema"])!="actual_base_16_native_counterfactual_v2" or tuple(a["source_order"])!=NAMES):
        raise ValueError("Base view source identity, schema or source order differs")
    return a

def _cov(matrix):
    return {k:float(matrix[i,j]) for k,(i,j) in zip(('xx','yy','zz','xy','xz','yz'),((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)))}

def adapt_task(task,frame,root=None):
    """Return a deep copy of one official-adapter task. Pass only result['inputs'] to the network."""
    if frame not in ('scene','actual_base'):raise ValueError("frame must be scene or actual_base")
    data=Path(root) if root is not None else ROOT
    result=deepcopy(task)
    meta=result['metadata'];scene=meta['scene_id'];model=meta['robot_model']
    if not re.fullmatch(r'phys_[a-f0-9]{64}',scene):raise ValueError("A verified physical scene identity is required")
    coords=result['inputs']['scene']['coordinate_system']
    if coords['output_frame']!='scene':raise ValueError("Expected the original scene-frame task")
    receipt=_read(data/'receipts'/(scene+'.json'));d=receipt['dataset']
    if d['scene_id']!=scene or d['robot_model']!=model or d['csv']!='data/'+scene+'.csv' or meta['split']!=receipt['plan']['evaluation_splits']['seen_model_scene_holdout']:
        raise ValueError("Receipt scene/model/source or within-model split differs")
    if (data/'fast_cache'/(scene+'.json')).exists():
        from fast_scene import verified_identities
        rows=verified_identities(scene,data)
    else:
        rows=_csv_rows(_stamp(data/d['csv']),d['sha256'])
    nominal=_read(data/'nominal_native'/(model+'.json'))
    model_rec=_read(data/'models'/(model+'.json'))
    exposed=result['inputs']['scene']['robot_nominal']
    if (exposed['robot_model']!=model or nominal['asset_sha256']!=model_rec['asset_sha256'] or
        nominal['arm_joint_names']!=exposed['arm_joint_names'] or nominal['validation_pose_count']<17):
        raise ValueError("Native nominal descriptor does not match this robot")
    for field in SCREW:exposed[field]=deepcopy(nominal[field])
    a=None
    if frame=='actual_base':
        sidecar=data/'base_views_v2'/(scene+'.json')
        seal=_read(sidecar)
        if seal['id']!=scene or seal['source_sha256']!=d['sha256'] or seal['native_conditions']!=1000:
            raise ValueError("Base view receipt does not match source")
        a=_npz(_stamp(sidecar.with_suffix('.npz')),seal['artifact_sha256'],scene,d['sha256'])
        if len(a['row_pose_index'])!=len(rows):raise ValueError("Base view row count differs")
        reference={k:deepcopy(coords[k]) for k in ('scene_frame','nominal_base_position_mm','nominal_base_orientation_wxyz','installation_rule')}
        coords.update(output_frame='actual_base',scene_frame={'datum':'actual_robot_base'},nominal_base_position_mm=[0.,0.,0.],
            nominal_base_orientation_wxyz=[1.,0.,0.,0.],installation_parameter_reference=reference,
            installation_rule='Installation values and completion targets retain their original workstation axes. Ideal pose uses the nominal base; observed pose uses the actual base.')
    for side in ('support','query'):
        maps=meta['records'][side];visible=result['inputs'][side]
        if len(maps)!=len(visible) or (side=='query' and len(maps)!=len(result['targets']['query'])):raise ValueError("Task record/row mapping length differs")
        for j,(mapping,record) in enumerate(zip(maps,visible)):
            idx=mapping['source_row_0based']
            if type(idx) is not int or not 0<=idx<len(rows):raise ValueError("Invalid task source row")
            sid,pose,rep,key,command=rows[idx]
            if (sid!=mapping['sample_id'] or pose!=mapping['pose_id'] or key!=model or
                not np.allclose(record['command_joint_deg'],command,atol=1e-9,rtol=0)):raise ValueError("Task sample, pose or command differs from verified row")
            if a is None:continue
            pi=int(a['row_pose_index'][idx]);mi=int(a['row_load_index'][idx])
            if sid!=f'{scene}_p{pi+1:03d}_m{mi}_r{rep+1}' or rep!=int(a['row_repeat_index'][idx]):raise ValueError("NPZ and CSV row identity differ")
            record['target_pose']=dict(position_mm=a['target_position_mm'][pi].tolist(),orientation_wxyz=a['target_orientation_wxyz'][pi].tolist())
            if side=='support':
                record['total_position_error_mm']=a['observed_total_position_mm'][idx].tolist()
                rotation=record['actual_orientation_wxyz']
                if rotation['observed_mask']:
                    rotation['value']=a['actual_orientation_wxyz'][pi,mi].tolist()
                elif rotation['value'] is not None:raise ValueError('Hidden support rotation unexpectedly has a value')
                continue
            y=result['targets']['query'][j]
            y['total_position_mean_mm']=a['total_position_mean_mm'][pi,mi].tolist()
            y['total_position_observed_mm']=a['observed_total_position_mm'][idx].tolist()
            y['total_orientation_rotvec_deg']=a['total_orientation_rotvec_deg'][pi,mi].tolist()
            for k,name in enumerate(NAMES):
                y['contributions'][name]['position_mean_mm']=a['source_position_mean_mm'][pi,mi,k].tolist()
                y['contributions'][name]['orientation_rotvec_deg']=a['source_orientation_rotvec_deg'][pi,mi,k].tolist()
            y['unknown_covariance_mm2']=_cov(a['unknown_contribution_cov_mm2'][pi,mi])
            y['observation_noise_covariance_mm2']=_cov(a['observation_noise_cov_mm2'][pi,mi])
    meta['output_frame']=frame
    return result
