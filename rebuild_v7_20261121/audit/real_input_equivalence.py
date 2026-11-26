import copy, hashlib, importlib.util, inspect, json
from pathlib import Path
import numpy as np
import torch
from rebuild_v7_20261121.training import data, public_api, real_eval as new

def module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def maximum(a,b):
    return float(np.max(np.abs(np.array(a,dtype=float)-np.array(b,dtype=float))))

root=data.R.parent
historical=root/'experiments/marginal_hits_v7/real_validation/internal/run_20261120_world'
release=data.read(data.T/'release.json')
assert release['code']['real_eval.py']==data.sha(Path(new.__file__))
old=module('old_inputs_audit_v7',historical/'run.py')
v6=module('alternative_reader_audit',root/'evaluation/v006/real_data.py')
oldgeo=module('historical_chain_audit',root/'experiments/source_identification_v6/mechanics/load_gate/code/geometry.py')
published=data.read(historical/'results.json')
manifest=old.old.frozen_manifest(); archived=old.old.projected_records(manifest,'test'); alternative=v6.read_records()
new.init()
assert Path(new.internal.__file__).resolve()==(root/'experiments/full_coverage_v2/evaluation/common.py').resolve()
assert 'projected_records(manifest, "test")' in inspect.getsource(new.init) or "projected_records(manifest, 'test')" in inspect.getsource(new.init)
class CapturedPublic(BaseException):
    pass
def capture(_net, public):
    raise CapturedPublic(public)
new.run_model=capture
counters={'cells':0,'old_registered_hashes_match':0,'new_matches_expected_input':0,'alternative_v006_numeric_input_matches':0}
stats={};robot_details={};frametags=set()
for c in published['cells']:
    name,budget,seed=c['code'],c['n'],c['seed']
    m=manifest[name];su=m['support_order'][str(seed)][:budget];qi=m['partitions']['test']
    before=old.old.task_input(name,su,qi,archived[name]);raw_alt=v6.task_input(name,su,qi,alternative[name])
    assert before==raw_alt
    counters['alternative_v006_numeric_input_matches']+=1
    before['scene']['coordinate_system']['output_frame']='world'
    before['scene']['coordinate_system']['scene_frame']={'datum':'fixed dataset-local reference; physical base registration unverified'}
    assert digest(before)==c['input_sha256'],(name,budget,seed,'original hash mismatch')
    counters['old_registered_hashes_match']+=1
    try:
        new.work(('four',name,'local',budget,seed))
    except CapturedPublic as e:
        actual=e.args[0]
    else:
        raise AssertionError('no public input intercepted')
    expected=copy.deepcopy(before);frame=expected['scene']['coordinate_system']['scene_frame'];current=actual['scene']['coordinate_system']['scene_frame']
    assert {k:v for k,v in frame.items() if k!='datum'}=={k:v for k,v in current.items() if k!='datum'}
    frametags.add((frame.get('datum'),current.get('datum')))
    expected['scene']['coordinate_system']['scene_frame']=copy.deepcopy(current)
    obsolete=expected['scene'].pop('installation_rotation_wxyz');assert not np.any(obsolete['observed_mask'])
    for row in expected['support']+expected['query']:row['load_group_observed']=False
    assert expected==actual,(name,budget,seed,'unexpected change in public inputs')
    counters['new_matches_expected_input']+=1
    pk=public_api.adapt(actual);stats.setdefault(name,{})
    def record(key,x):stats[name][key]=max(stats[name].get(key,0.),float(x))
    for split in ('support','query'):
        pp=pk[split];rows=before[split]
        for key,reference in [('q',[r['command_joint_deg'] for r in rows]),('p',[r['target_pose']['position_mm'] for r in rows]),('quat',[r['target_pose']['orientation_wxyz'] for r in rows])]:
            record(split+'_'+key,maximum(pp[key],reference))
        ax,origins,_,has,_=oldgeo.chain(torch.deg2rad(pp['q']),pp['p']/1000,before['scene']);assert has
        record(split+'_axis_dif',maximum(pp['axes'],ax));record(split+'_origin_mm',maximum(pp['origins'],origins*1000))
    yy=np.array([row['total_position_error_mm'] for row in before['support']])
    record('support_observed_minus_command',maximum(pk['observed'][:,:3],yy))
    record('support_measured_xyz_reconstructed',maximum(pk['support']['p'].numpy()+pk['observed'][:,:3].numpy(),np.array([r['target_pose']['position_mm'] for r in before['support']])+yy))
    robot=actual['scene']['robot_nominal']
    if name=='UR5':
        robot_details[name]={'nominal_robot_sha256':digest(robot),'joint_frames_sha256':digest(robot['joint_frames']),'joint_frame_count':len(robot['joint_frames']),'joint_names':robot['arm_joint_names'],'rated_payload_kg':robot['rated_payload_kg'],'reach_mm':robot['reach_reference_mm'],'root_to_base':robot['root_body_to_base_matrix_m'],'last_body_to_tcp':robot['last_body_to_tcp_matrix_m'],'tcp_definition':robot['tcp_definition'],'separate_flange_pose_present':any('nominal_flange_pose' in r for r in before['support']+before['query']),'provided_world_frame':actual['scene']['coordinate_system']['output_frame']}
    counters['cells']+=1
assert counters['cells']==80 and all(v==0 for d in stats.values() for v in d.values())
print(json.dumps({'checkpoint':release['checkpoint_sha256'],'formal_reader':str(Path(new.internal.__file__).relative_to(root)),'counters':counters,'max_input_differences':stats,'UR5':robot_details['UR5'],'frame_texts':sorted(frametags),'other_changes':'Removed masked independent mounting-rotation placeholder; explicitly masked artificial per-record load tokens in all four-robot records.'},ensure_ascii=True,allow_nan=False))
