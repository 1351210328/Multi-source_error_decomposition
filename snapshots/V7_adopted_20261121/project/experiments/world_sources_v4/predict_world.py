"""Predict closed source contributions using the fixed workcell world datum."""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREV=ROOT/'experiments/source_refinement_v3'
OLD=PREV/'models/inv_v2_delta4_no_gate_e2'
# Reuse the public schema, numeric validation and nominal FK of the frozen release.
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location('validated_world_parent',OLD/'predict.py')
interface=importlib.util.module_from_spec(spec)
spec.loader.exec_module(interface)
sys.path.remove(str(OLD))

def world_inputs(public):
    cs=public['scene']['coordinate_system']
    if cs.get('output_frame') not in ('world','scene','world_frame'):
        raise ValueError('Measurements and commands must be registered to a fixed workcell world')
    for role in ('support','query'):
        for row in public[role]:
            pose=row.get('target_pose')
            if pose is not None and (pose.get('orientation_available',True) is False or pose.get('position_available',True) is False):
                raise ValueError('Incomplete nominal TCP pose; supply valid forward kinematics or a complete pose')
    inp=deepcopy(public)
    # The archived simulation calls its fixed world datum "scene". This normalizes
    # its identifier only and never converts a physical vector or supplies registration.
    inp['scene']['coordinate_system']['output_frame']='scene'
    return inp

def get_predictor():
    active=json.loads((HERE/'release.json').read_text())
    checkpoint=ROOT/active['checkpoint']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=active['checkpoint_sha256']:
        raise RuntimeError('Selected checkpoint failed its integrity check')
    return interface.FrozenScenePredictor(checkpoint,ROOT/active['code_dir'])

def predict(predictor,public):
    result=predictor.predict(world_inputs(public))
    result['output_frame']='world'
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    doc=json.loads(a.input.read_text())
    out=json.dumps(predict(get_predictor(),doc.get('inputs',doc)),indent=2,allow_nan=False)+'\n'
    if a.output:
        with a.output.open('x') as f:f.write(out)
    else:sys.stdout.write(out)

if __name__=='__main__':
    main()

