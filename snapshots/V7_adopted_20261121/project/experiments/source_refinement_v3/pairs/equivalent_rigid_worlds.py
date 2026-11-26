"""Exact physical nonidentifiability of a base transform about J1 versus a J1 encoder zero offset."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation as R
from dataset import HERE,PROD,read,digest,tables
from audit_data import atomic
def rotation_about_axis(axis,center,rad):
    rot=R.from_rotvec(rad*np.array(axis)).as_matrix()
    out=np.eye(4);out[:3,:3]=rot;out[:3,3]=center-rot@center
    return out
def transform_one(q,axes,centers,M):
    t=np.eye(4)
    for v,axis,c in zip(q,axes,centers):t=t@rotation_about_axis(axis,c,v)
    return t@M
def main():
    alpha=np.deg2rad(.08);parents,_=tables()
    results=[]
    for pid,p in parents.items():
        if p['role']!='development':continue
        spec=PROD/'nominal_native'/(p['model']+'.json');desc=read(spec)
        axes=np.array(desc['joint_axes_at_zero']);centers=np.array(desc['joint_origins_at_zero_mm'])
        M=np.eye(4);M[:3,3]=desc['nominal_tcp_at_zero_position_mm'];M[:3,:3]=R.from_quat(desc['nominal_tcp_at_zero_wxyz'],scalar_first=True).as_matrix()
        X=rotation_about_axis(axes[0],centers[0],alpha)
        root=Path(p['root']);cfg=read(root/'scenes'/(pid+'.json'));xyz=[];angle=[];signal=[];nom=[]
        with np.load(root/'fast_cache'/(pid+'.npz'),allow_pickle=False) as a:
            names=a['fields'].tolist();x=a['values'][(a['mass']==0)&(a['repeat']==0)]
            qs=np.deg2rad(x[:,[names.index(f'joint_angle_ideal_{i}_deg') for i in range(1,7)]])
            actual=x[:,[names.index(f'tcp_position_ideal_{i}_mm') for i in 'xyz']]
        assert len(qs)==200
        rot=R.from_quat(cfg['nominal_base_quaternion_wxyz'],scalar_first=True).as_matrix()
        origin=np.array(cfg['nominal_base_position_scene_mm'])
        for q,y in zip(qs,actual):
            target=transform_one(q,axes,centers,M)
            A=X@target
            qb=q.copy();qb[0]+=alpha
            B=transform_one(qb,axes,centers,M)
            signal.append(np.linalg.norm(A[:3,3]-target[:3,3]))
            xyz.append(np.linalg.norm(A[:3,3]-B[:3,3]))
            angle.append(float(R.from_matrix(A[:3,:3]@B[:3,:3].T).magnitude()*180/np.pi))
            nom.append(float(np.linalg.norm(rot@target[:3,3]+origin-y)))
        results.append(dict(model=p['model'],parent=pid,nominal_descriptor_sha256=digest(spec),n=len(xyz),
                    identical_worlds_xyz_max_mm=max(xyz),identical_worlds_orientation_max_deg=max(angle),
                    target_native_agreement_rms_mm=float(np.mean(np.square(nom))**.5),source_signal_rms_mm=float(np.mean(np.square(signal))**.5),
                    individual_source_minimax_rms_lower_bound_mm=float(np.mean(np.square(signal))**.5/2.)))
    out=dict(definition='no payload, no unknown field, unobserved installation/joint parameters; stationary workstation frame. World A applies a base transform about the first nominal joint axis. World B instead offsets joint one by +alpha. For each public commanded pose q, exp(S1 alpha) FK(q) = FK(q+alpha e1), including orientation. Only the active source carries the resulting displacement. Identical geometry, orientation, labels on support totals, masks and commands give identical public conditional tasks for arbitrarily many support observations. Half the single-source signal is the worst-case RMS lower bound for each source by triangle inequality. No simulated corrections were inserted into the official scored interventions.',
             analytic_scope='Exact identity in the nominal PoE chain, not an additional Isaac source record or real experiment. Native command and target reference reported for physical scale.',
             orientation_individual_source_minimax_lower_bound_deg=.04,alpha_deg=.08,rows=results,parents=len(results),
             configurations=sum(r['n'] for r in results),max_xyz_mm=max(r['identical_worlds_xyz_max_mm'] for r in results),
             max_angle_deg=max(r['identical_worlds_orientation_max_deg'] for r in results),minimax_rms_model_macro_mm=float(np.mean([r['individual_source_minimax_rms_lower_bound_mm'] for r in results])))
    assert out['max_xyz_mm']<1e-8 and out['max_angle_deg']<1e-8
    atomic(HERE/'equivalent_rigid_worlds.json',out);print(out['configurations'],out['max_xyz_mm'],out['max_angle_deg'],out['minimax_rms_model_macro_mm'],max(r['target_native_agreement_rms_mm'] for r in results))
if __name__=='__main__':main()

