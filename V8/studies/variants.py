"""Single-mechanism interventions from newly simulated native coalition states."""
from copy import deepcopy
from hashlib import sha256
from math import factorial
import numpy as np
from scipy.spatial.transform import Rotation

NAMES=('installation_translation','effective_joint_offsets','payload_compliance','unknown_field')
def shapley(states):
    states=np.asarray(states,dtype=np.float64)
    g=[]
    for source in range(3):
        dest=np.zeros_like(states[:,:,0])
        for mask in range(8):
            if mask&(1<<source):continue
            k=mask.bit_count()
            w=factorial(k)*factorial(2-k)/6
            dest+=w*(states[:,:,mask|(1<<source)]-states[:,:,mask])
        g.append(dest)
    return np.stack(g,axis=2)
def actual_quat(target,rv):
    nq,nm=rv.shape[:2]
    b=Rotation.from_quat(np.repeat(target[:,None,[1,2,3,0]],nm,axis=1).reshape(-1,4))
    rot=Rotation.from_rotvec(rv.reshape(-1,3),degrees=True)*b
    return rot.as_quat()[:,[3,0,1,2]].reshape(nq,nm,4)
def source_off(arr,meta,which):
    if which not in range(4):raise ValueError('unknown source')
    a=dict(arr);m=deepcopy(meta)
    p=np.asarray(arr['counterfactual_position_mm'],dtype=np.float64)
    r=np.asarray(arr['counterfactual_rotvec_deg'],dtype=np.float64)
    pose=np.asarray(arr['row_pose'],int);mass=np.asarray(arr['row_mass'],int)
    u=np.asarray(arr['source_position_mm'][:,:,3],float)
    noise=arr['observed_position_mm']-(p[:,:,7]+u)[pose,mass]
    if which<3:
        mask=np.arange(8)&~(1<<which)
        p=p[:,:,mask].copy();r=r[:,:,mask].copy()
        k=['installation_translation_scene_mm','joint_offset_deg','joint_compliance_rad_per_nm'][which]
        m[k]=np.zeros_like(m[k]).tolist()
    else:u=np.zeros_like(u)
    a['counterfactual_position_mm']=p;a['counterfactual_rotvec_deg']=r
    a['source_position_mm']=np.concatenate([shapley(p),u[:,:,None]],axis=2)
    a['source_orientation_deg']=np.concatenate([shapley(r),np.zeros_like(u[:,:,None])],axis=2)
    a['actual_quat_wxyz']=actual_quat(np.asarray(a['target_quat_wxyz']),r[:,:,7])
    a['observed_quat_wxyz']=a['actual_quat_wxyz'][pose,mass]
    if 'observed_rotvec_deg' in arr:
        full=r[:,:,7];a['observed_rotvec_deg']=full if arr['observed_rotvec_deg'].shape==full.shape else full[pose,mass]
    a['observed_position_mm']=(p[:,:,7]+u)[pose,mass]+noise
    expected=p[:,:,7]-p[:,:,0]+u
    if not np.allclose(a['source_position_mm'].sum(2),expected,rtol=0,atol=.00001):raise ArithmeticError('intervention closure')
    if np.max(np.abs(a['source_position_mm'][:,:,which]))>1e-8:raise ArithmeticError('intervened mechanism not disabled')
    return a,m
def alternate_field(arr,meta,robot,sid):
    # The seed is simulation bookkeeping only. Neither the model nor support selector receives it.
    seed=int.from_bytes(sha256(('spectral-v1|'+sid).encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    pos=np.asarray(arr['target_position_mm'],float)/float(robot['reach_reference_mm'])
    rot=Rotation.from_quat(np.asarray(arr['target_quat_wxyz'])[:,[1,2,3,0]]).as_matrix().reshape(-1,9)
    mass=np.asarray(arr['masses_kg'],float)/float(robot['rated_payload_kg'])
    basis=9
    x=(pos@rng.normal(0,2.4,(3,basis))+rot@rng.normal(0,.48,(9,basis)))[:,None,:]
    phase=x+mass[None,:,None]*rng.normal(0,1.4,basis)+rng.uniform(-np.pi,np.pi,basis)
    waves=np.sin(phase)@rng.normal(size=(basis,3))+0.35*np.sin(2*phase)@rng.normal(size=(basis,3))
    orig=arr['source_position_mm'][:,:,3].astype(float)
    # One scale per world axis for the whole scene, fitted solely as synthetic generator design.
    old_rms=np.sqrt(np.mean(orig**2,axis=(0,1)))
    alt=waves*(old_rms/np.maximum(np.sqrt(np.mean(waves**2,axis=(0,1))),1e-12))
    p,mass_id=arr['row_pose'].astype(int),arr['row_mass'].astype(int)
    a=dict(arr);a['source_position_mm']=np.array(a['source_position_mm'],dtype=float)
    a['source_position_mm'][:,:,3]=alt
    a['observed_position_mm']=np.asarray(a['observed_position_mm'])+(alt-orig)[p,mass_id]
    return a,deepcopy(meta)

