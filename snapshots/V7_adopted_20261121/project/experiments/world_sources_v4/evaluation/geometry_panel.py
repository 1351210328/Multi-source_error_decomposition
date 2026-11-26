"""An analytic world-frame stress test on anonymous, newly generated six-axis geometries."""
import argparse
from copy import deepcopy
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from inference.predict import load_model_class

def pose(matrices):
    quats=Rotation.from_matrix(matrices[:,:3,:3]).as_quat(scalar_first=True)
    return [dict(position_mm=p.tolist(),orientation_wxyz=q.tolist())
            for p,q in zip(matrices[:,:3,3],quats)]

def block(value=None):
    return dict(value=value,observed_mask=int(value is not None))

class Arm:
    def __init__(self,rng):
        # Distances (mm), twists and joint zero configurations represent nominal design.
        self.a=np.array([0,320,980,-55,0,0])*rng.uniform(.65,1.25,6)
        self.d=np.array([530,0,0,890,0,195])*rng.uniform(.65,1.25,6)
        self.alpha=np.array([0,-90,0,-90,90,-90])+rng.uniform(-1.5,1.5,6)
        self.bias=np.array([0,0,-90,0,0,180])+rng.uniform(-2,2,6)
        self.tip=np.array([87,-24,66])*rng.uniform(.65,1.25,3)
        self.sign=np.array([-1,1,1,-1,1,-1])
        self.rating=float(rng.uniform(75,220))
        self.fixed=[]
        for a,d,alpha,bias in zip(self.a,self.d,self.alpha,self.bias):
            rx=Rotation.from_euler('x',alpha,degrees=True).as_matrix()
            m=np.eye(4);m[:3,:3]=rx@Rotation.from_euler('z',bias,degrees=True).as_matrix()
            m[:3,3]=np.array([a,0,0])+rx@np.array([0,0,d]);self.fixed.append(m)

    def fk(self,q):
        n=len(q);state=np.broadcast_to(np.eye(4),(n,4,4)).copy()
        axes=[];origins=[]
        for j,(m,sign) in enumerate(zip(self.fixed,self.sign)):
            state=state@m
            axes.append(state[:,:3,2].copy()*sign);origins.append(state[:,:3,3].copy())
            ang=sign*q[:,j];c=np.cos(ang);s=np.sin(ang)
            x,y=state[:,:3,0].copy(),state[:,:3,1].copy()
            state[:,:3,0]=c[:,None]*x+s[:,None]*y
            state[:,:3,1]=-s[:,None]*x+c[:,None]*y
        tcp=state.copy();tcp[:,:3,3]+=state[:,:3,:3]@self.tip
        return state,tcp,np.stack(axes,1),np.stack(origins,1)

    def geometric_inputs(self):
        flange,tcp,axes,origins=self.fk(np.zeros((1,6)))
        frames=[]
        for j,m in enumerate(self.fixed):
            p=m.copy();p[:3,3]/=1000
            frames.append(dict(name=f'J{j+1}',parent_body=f'link{j}',child_body=f'link{j+1}',
                              axis_in_joint_frame=[0,0,float(self.sign[j])],parent_to_joint_matrix_m=p.tolist(),
                              child_to_joint_matrix_m=np.eye(4).tolist()))
        tip=np.eye(4);tip[:3,3]=self.tip/1000
        zero=pose(tcp)[0]
        return dict(robot_model='anonymous_serial_arm',arm_joint_names=[f'J{j+1}' for j in range(6)],
                    joint_frames=frames,joint_axes_at_zero=axes[0].tolist(),joint_origins_at_zero_mm=origins[0].tolist(),
                    root_body_to_base_matrix_m=np.eye(4).tolist(),last_body_to_tcp_matrix_m=tip.tolist(),
                    nominal_tcp_at_zero_wxyz=zero['orientation_wxyz'],nominal_tcp_at_zero_position_mm=zero['position_mm'],
                    tcp_definition='tool point on rigid flange',reach_reference_mm=float(np.abs(self.a).sum()+self.d[3]+self.d[5]),rated_payload_kg=self.rating)

def installation(arm,rng):
    n_pose=160;mass_order=np.array([0.,.21,.48])*arm.rating
    commands=np.deg2rad(rng.uniform([-95,-60,-65,-120,-70,-120],[95,55,70,120,70,120],(n_pose,6)))
    q=np.repeat(commands,3,axis=0)
    tags=np.tile(np.arange(3),n_pose)
    mass=mass_order[tags]
    flange,tcp,_,_=arm.fk(q)
    com=np.array([0.,0.,95.])
    t=rng.normal(0,.95,3);rotation=Rotation.from_rotvec(np.r_[rng.normal(0,.055,2),0.],degrees=True).as_matrix()
    offset=np.deg2rad(rng.normal(0,.043,6));compliance=np.exp(rng.uniform(np.log(3e-8),np.log(9e-7),6))
    fields={}
    for state in range(8):
        rot=rotation if state&1 else np.eye(3)
        shift=t if state&1 else 0.
        ref=q+(offset if state&2 else 0.)
        current=ref.copy()
        if state&4:
            g=rot.T@np.array([0.,0.,-9.81])
            for it in range(10):
                f,_,ax,oc=arm.fk(current)
                point=f[:,:3,3]+f[:,:3,:3]@com
                lever=(point[:,None,:]-oc)/1000
                torque=np.sum(np.cross(lever,mass[:,None,None]*g)*ax,axis=-1)
                updated=ref+torque*compliance
                diff=np.max(np.abs(updated-current));current=updated
                if diff<1e-12:break
            if diff>1e-10:raise ValueError('static equilibrium failed')
        _,actual,_,_=arm.fk(current)
        pos=actual[:,:3,3]@rot.T+shift-tcp[:,:3,3]
        angular=Rotation.from_matrix(rot@actual[:,:3,:3]@tcp[:,:3,:3].transpose(0,2,1)).as_rotvec(degrees=True)
        fields[state]=np.column_stack([pos,angular])
    truth=np.zeros((len(q),4,6))
    for order in permutations(range(3)):
        state=0
        for j in order:
            nxt=state|(1<<j);truth[:,j]+=(fields[nxt]-fields[state])/6;state=nxt
    u=np.column_stack((np.ones(len(q)),np.sin(q[:,0]+q[:,2]),np.cos(q[:,1]-q[:,4]),mass/arm.rating))
    truth[:,3,:3]=u@rng.normal(0,.3,(4,3))
    truth[:,3,3:]=u@rng.normal(0,.008,(4,3))
    total=fields[7]+truth[:,3]
    if np.max(np.abs(total-truth.sum(1)))>1e-8:raise ValueError('Shapley label closure')
    y=total[:,:3]+rng.normal(0,.01,(len(q),3))
    coordinate_system=dict(output_frame='scene',nominal_base_position_mm=[0,0,0],nominal_base_orientation_wxyz=[1,0,0,0],
        units=dict(position='mm',angle='deg',compliance='rad/(N*m)',structure_matrix_translation='m'),
        scene_frame=dict(datum='fixed test-cell world',up_axis='Z',gravity_m_s2=[0,0,-9.81]))
    scene=dict(robot_nominal=arm.geometric_inputs(),coordinate_system=coordinate_system,fixed_auxiliary_joint_positions_rad={})
    scene.update({f:block() for f in ('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm')})
    loads={str(i):dict(mass_kg=block(float(m)),com_flange_mm=block(com.tolist())) for i,m in enumerate(mass_order)}
    fpose,tpose=pose(flange),pose(tcp)
    def row(i,support):
        r=dict(command_joint_deg=np.rad2deg(q[i]).tolist(),target_pose=tpose[i],nominal_flange_pose=fpose[i],load_group=str(tags[i]))
        if support:
            r['total_position_error_mm']=y[i].tolist()
            for k in ('actual_orientation_wxyz','joint_feedback_deg','measurement_precision_mm','measurement_method','data_quality','repeat_index','batch_token'):r[k]=block()
        return r
    order=rng.permutation(n_pose);support_poses=order[:96];query_ids=(3*order[96:,None]+np.arange(3)).ravel()
    load_first=rng.integers(0,3,len(support_poses))
    pool=np.concatenate([3*support_poses+(load_first+k)%3 for k in range(3)])
    assert len(set(pool)&set(query_ids))==0
    inputs=dict(scene=scene,load_groups=loads,query=[row(i,False) for i in query_ids])
    return inputs,[row(i,True) for i in pool],truth[query_ids],total[query_ids]

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True);parser.add_argument('--code',type=Path,required=True);parser.add_argument('--checkpoint',type=Path,required=True)
    a=parser.parse_args();torch.set_num_threads(1)
    spec=json.loads((HERE/'geometry_protocol.json').read_text())
    rng=np.random.default_rng(spec['geometry_seed'])
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=load_model_class(a.code.resolve())(**ck['model_kwargs'])
    model.load_state_dict(ck['state_dict']);model.eval()
    records=[]
    for g in range(spec['geometry_count']):
        arm=Arm(rng)
        for i in range(spec['installations_per_geometry']):
            inp,support,truth,total=installation(arm,rng)
            for b in spec['budgets']:
                task=dict(inp,support=support[:b])
                with torch.inference_mode():pred=model(task)
                p=pred['parts'].double().numpy();t=pred['total'].double().numpy()
                if np.max(np.abs(p.sum(1)-t))>1e-4:raise ValueError('source sum mismatch')
                mean=np.mean([r['total_position_error_mm'] for r in support[:b]],axis=0)
                err=(p-truth).reshape(len(p),4,2,3)
                records.append(dict(geometry=g,installation=i,budget=b,n=len(total),
                    total_sse=np.square((t-total).reshape(-1,2,3)).sum((0,2)).tolist(),
                    source_sse=np.square(err).sum((0,3)).tolist(),
                    zero_position_sse=float(np.square(total[:,:3]).sum()),mean_support_sse=float(np.square(total[:,:3]-mean).sum())))
    summary=[]
    for b in spec['budgets']:
        rr=[v for v in records if v['budget']==b];n=sum(v['n'] for v in rr)
        rms=lambda k:np.sqrt(np.sum([v[k] for v in rr],axis=0)/n).tolist()
        summary.append(dict(budget=b,queries=n,total_rms=rms('total_sse'),source_rms=rms('source_sse'),
                            zero_position_rmse_mm=rms('zero_position_sse'),mean_support_rmse_mm=rms('mean_support_sse')))
    result=dict(checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256((HERE/'geometry_protocol.json').read_bytes()).hexdigest(),summary=summary,records=records)
    (HERE/('geometry_'+a.tag+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary),flush=True)
if __name__=='__main__':
    run()
