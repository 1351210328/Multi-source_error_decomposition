"""Version 2 real task projection. Public exact KUKA chains, query labels never enter."""
from pathlib import Path
import functools
import hashlib
import importlib.util
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
BASE=Path(__file__).resolve().parent
ROOT=BASE.parent/'v001'
def load_module(label,path):
    spec=importlib.util.spec_from_file_location(label,path); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
v1=load_module('real_data_v1',ROOT/'real_data.py')
read_records, frozen_manifest, metrics, ROBOTS, SEEDS, BUDGETS=[getattr(v1,n) for n in ('read_records','frozen_manifest','metrics','ROBOTS','SEEDS','BUDGETS')]
from collections import namedtuple
FixedChain=namedtuple('FixedChain','fields assets flange_frame')
models={'R2700':'kr210_r2700_2','R3100':'kr210_r3100_2','R3330':'kr240_r3330'}
def xyz(s):
    return [float(a) for a in s.replace('${pi/2}',str(np.pi/2)).replace('${pi}',str(np.pi)).split()]
def origin(j):
    a=j.find('origin')
    m=np.eye(4);m[:3,3]=xyz(a.get('xyz'));m[:3,:3]=Rotation.from_euler('xyz',xyz(a.get('rpy'))).as_matrix()
    return m
@functools.lru_cache
def describe(code):
    name=models[code]; path=ROOT/'kuka_nominal'/f'{name}_macro.xacro'
    tree=ET.parse(path);frames=[];assets=[];limits=[]
    rev=[j for j in tree.iter('joint') if j.get('type')=='revolute']
    for j in rev:
        axis=xyz(j.find('axis').get('xyz'));p=origin(j)
        other=np.eye(4)
        frames.append({'name':j.get('name').replace('${prefix}',''),'parent_body':j.find('parent').get('link').replace('${prefix}',''),'child_body':j.find('child').get('link').replace('${prefix}',''),'axis_in_joint_frame':axis,'parent_to_joint_matrix_m':p.tolist(),'child_to_joint_matrix_m':other.tolist()})
        lim=j.find('limit');limits.append(np.rad2deg([float(lim.get('lower')),float(lim.get('upper'))]).tolist());assets.append((p,np.array(axis)))
    flange=origin(next(j for j in tree.iter('joint') if j.get('name').endswith('-flange')))
    fields={'robot_model':name,'arm_joint_names':[f['name'] for f in frames],'joint_limits_deg':limits,'joint_frames':frames,'root_body_to_base_matrix_m':np.eye(4).tolist(),'geometry_available':True,'rated_payload_kg':240 if code=='R3330' else 210,'reach_reference_mm':{'R2700':2700.,'R3100':3100.,'R3330':3330.}[code],'kinematic_source_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    return FixedChain(fields,assets,flange)
def flange_fk(q, chain):
    T=np.tile(np.eye(4),(len(q),1,1))
    for col,(o,axis) in enumerate(chain.assets):
        r=np.tile(np.eye(4),(len(q),1,1))
        r[:,:3,:3]=Rotation.from_rotvec(np.deg2rad(q[:,col])[:,None]*axis).as_matrix()
        T=T@o@r
    return T@chain.flange_frame
def task_input(code, support_ids, query_ids, records):
    ids=support_ids+query_ids
    value=v1.task_input(code,support_ids,query_ids,records)
    if code=='UR5':return value
    chain=describe(code)
    T=flange_fk(np.array([records[k]['q'] for k in ids]),chain)
    pos=np.array([records[k]['p'] for k in ids])
    offset=np.zeros(3,dtype=float);ns=len(support_ids)
    if code=='R3330':
        if not ns:return value
        # R is in SO(3), so (sum R^T R)^-1 sum R^T(y-t) is the average below.
        offset=np.einsum('nij,ni->nj',T[:ns,:3,:3],pos[:ns]/1000-T[:ns,:3,3]).mean(0)
    end=chain.flange_frame.copy();end[:3,3]+=end[:3,:3]@offset
    robot=dict(chain.fields,last_body_to_tcp_matrix_m=end.tolist(),tcp_definition='Commanded point in base, axes defined parallel to REP-103 flange; nominal orientation derived by FK.',flange_to_tcp_m=offset.tolist(),tcp_origin_source='support commanded XYZ only' if code=='R3330' else 'asset flange origin matched to controller command positions')
    value['scene']['robot_nominal']=robot
    quat=Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]]
    for i,r in enumerate(value['support']+value['query']):
        r['nominal_flange_pose']={'position_mm':(T[i,:3,3]*1000).tolist(),'orientation_wxyz':quat[i].tolist()}
        r['target_pose'].update(orientation_wxyz=quat[i].tolist(),orientation_available=True,orientation_source='canonical_flange_aligned_nominal_FK')
    return value
