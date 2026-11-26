"""Generate actual-base targets from all sixteen source states in the physical generation pass."""
import csv, hashlib, json, math, os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

NAMES=('installation','joint','payload','unknown')
def weights(n):
    w=np.zeros((n,2**n))
    for i in range(n):
        for s in range(2**n):
            if s&(1<<i):continue
            k=s.bit_count();a=math.factorial(k)*math.factorial(n-k-1)/math.factorial(n)
            w[i,s|(1<<i)]+=a;w[i,s]-=a
    return w
W4=weights(4);W3=weights(3)
def quat(m):
    q=R.from_matrix(m).as_quat()
    if q[3]<0:q=-q
    return q[[3,0,1,2]]
def arr(row,name,unit,axes='xyz'):
    return np.array([float(row[f'{name}_{a}{unit}']) for a in axes])
class BaseTargets:
    def __init__(self,scene,nominal,actual,masses,repeats):
        frames=np.linalg.inv(np.stack([nominal,actual]))
        self.inverse=frames
        self.by_mask=frames[np.arange(8)%2]
        self.axis=actual[:3,:3].T;self.mean_axis=(self.axis+nominal[:3,:3].T)/2
        rows=int(sum(repeats)*len(masses))
        self.arrays=dict(target_position_mm=np.empty((200,3)),target_orientation_wxyz=np.empty((200,4)),
             total_position_mean_mm=np.empty((200,5,3)),total_orientation_rotvec_deg=np.empty((200,5,3)),
             source_position_mean_mm=np.empty((200,5,4,3)),source_orientation_rotvec_deg=np.empty((200,5,4,3)),
             actual_orientation_wxyz=np.empty((200,5,4)),observation_noise_cov_mm2=np.empty((200,5,3,3)),
             unknown_contribution_cov_mm2=np.empty((200,5,3,3)),observed_total_position_mm=np.empty((rows,3)),
             row_pose_index=np.empty(rows,dtype=np.int16),row_load_index=np.empty(rows,dtype=np.int8),
             row_repeat_index=np.empty(rows,dtype=np.int8),source_order=np.array(NAMES),payload_mass_kg=np.array(masses),
             physical_id=np.array(scene),schema=np.array('actual_base_16_native_counterfactual_v2'))
    def condition(self,pose,load,world_states,mu,cov):
        st=self.by_mask@np.stack([s[0] for s in world_states])
        xyz=st[:,:3,3]*1000
        angles=R.from_matrix(st[:,:3,:3]@st[0,:3,:3].T).as_rotvec(degrees=True)
        points16=np.concatenate((xyz,xyz+self.by_mask[:,:3,:3]@mu))
        parts=W4@points16
        orient=W4@np.concatenate((angles,angles))
        final=xyz[7]-xyz[0]+self.axis@mu
        analytic=W3@xyz
        correction=(self.axis-self.inverse[0,:3,:3])@mu/2
        analytic[0]+=correction
        if not np.allclose(parts,np.vstack([analytic,self.mean_axis@mu]),rtol=0,atol=2e-9):
            raise ValueError('Four-source Shapley / analytic base interaction mismatch')
        if not np.allclose(parts.sum(0),final,atol=2e-9,rtol=0) or not np.allclose(orient.sum(0),angles[7],atol=2e-9,rtol=0):
            raise ValueError('Base-frame contribution closure failed')
        a=self.arrays
        a['target_position_mm'][pose]=xyz[0];a['target_orientation_wxyz'][pose]=quat(st[0,:3,:3])
        a['total_position_mean_mm'][pose,load]=final;a['source_position_mean_mm'][pose,load]=parts
        a['total_orientation_rotvec_deg'][pose,load]=angles[7];a['source_orientation_rotvec_deg'][pose,load]=orient
        a['actual_orientation_wxyz'][pose,load]=quat(st[7,:3,:3])
        a['observation_noise_cov_mm2'][pose,load]=self.axis@cov@self.axis.T
        a['unknown_contribution_cov_mm2'][pose,load]=self.mean_axis@cov@self.mean_axis.T
    def record(self,row,pose,load,repeat,final_scene_mm):
        a=self.arrays
        a['row_pose_index'][row]=pose;a['row_load_index'][row]=load;a['row_repeat_index'][row]=repeat-1
        a['observed_total_position_mm'][row]=self.axis@final_scene_mm+1000*self.inverse[1,:3,3]-a['target_position_mm'][pose]
    def save(self,path,csv_hash):
        self.arrays['scene_csv_sha256']=np.array(csv_hash)
        np.savez_compressed(path,**self.arrays)
def verify_serialization(path,csv_path,nominal,actual):
    frame=np.linalg.inv(np.stack([nominal,actual]))
    with np.load(path) as base, csv_path.open() as handle:
        err=[];target_delta=[];angle_delta=[]
        for i,row in enumerate(csv.DictReader(handle)):
            pi=int(row['pose_id'][1:])-1
            # Avoid repeated NPZ decompression in the row loop.
            if i==0:
                pos,cut,qpose,loads,angles,idx=[base[k] for k in ('observed_total_position_mm','target_position_mm','target_orientation_wxyz','row_load_index','total_orientation_rotvec_deg','row_pose_index')]
            mi=int(loads[i]);assert pi==idx[i]
            pp=frame[0,:3,:3]@arr(row,'tcp_position_ideal','_mm')+1000*frame[0,:3,3]
            pa=frame[1,:3,:3]@arr(row,'tcp_position_actual','_mm')+1000*frame[1,:3,3]
            err.append(np.linalg.norm(pa-pp-pos[i]));target_delta.append(np.linalg.norm(cut[pi]-pp))
            if row['repeat_id']=='1':
                r0=frame[0,:3,:3]@R.from_quat(arr(row,'tcp_quaternion_ideal','','wxyz')[[1,2,3,0]]).as_matrix()
                r1=frame[1,:3,:3]@R.from_quat(arr(row,'tcp_quaternion_actual','','wxyz')[[1,2,3,0]]).as_matrix()
                diff=R.from_matrix(r1@r0.T).as_rotvec(degrees=True)-angles[pi,mi];angle_delta.append(np.linalg.norm(diff))
        result=dict(max_exported_observed_base_mm=float(max(err)),max_nominal_base_delta_mm=float(max(target_delta)),
                    max_exported_actual_base_rotation_deg=float(max(angle_delta)))
        if max(err)>1e-6 or max(target_delta)>1e-6 or max(angle_delta)>1e-7:raise ValueError(f"Base export/readback mismatch {result}")
        return result
