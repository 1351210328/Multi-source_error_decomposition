"""Exact rigid serial-chain gauge example: end-effector-only observations cannot identify two sources."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from tools_model import HERE,atomic

def trans(v):
    t=np.eye(4);t[:3,3]=v;return t

def rot(axis,rad):
    t=np.eye(4);t[:3,:3]=Rotation.from_rotvec(rad*np.asarray(axis)).as_matrix();return t

def main():
    rng=np.random.default_rng(71)
    angles=rng.uniform(-2.4,2.4,(97,6));axes=np.array([[0,0,1],[0,1,0],[0,1,0],[1,0,0],[0,1,0],[1,0,0]])
    offsets=np.array([[0,0,120],[280,0,0],[230,0,0],[120,0,0],[80,0,0],[60,0,0]],float)
    base=trans([120,25,330])@rot([0,1,0],.13);pivot=np.array([30.,20.,0.])
    def first(q):return trans(pivot)@rot(axes[0],q)@trans(-pivot)
    def fk(b,z,q):
        h=b@first(q[0]+z)@trans(offsets[0])
        for a,l,dist in zip(axes[1:],q[1:],offsets[1:]):h=h@rot(a,l)@trans(dist)
        return h
    # A: base screw perturbation only. B: joint offset only. Identical all-info
    # reference in public schema except the hidden source parameters themselves.
    a=np.deg2rad(.12);errors=[];identity=[];bounds=[]
    for q in angles:
        n=fk(base,0.,q)
        inst=fk(base@first(a),0.,q);joint=fk(base,a,q)
        errors.append(float(np.max(abs(inst-joint))))
        # Since exactly one mechanism is on in each scene, its additive Shapley
        # value is all of the total and every other single-position source is 0.
        x=inst[:3,3]-n[:3,3];bounds.append(float(np.linalg.norm(x)/2))
        identity.append(float(np.linalg.norm(joint[:3,3]-inst[:3,3])))
    assert max(errors)<1e-10 and max(bounds)>0.1
    atomic(HERE/"checks/gauge.json",{"n":len(angles),"base_screw_or_first_zero_deg":float(np.rad2deg(a)),
        "max_end_pose_matrix_difference_mm_translation_or_dimensionless_rotation":max(errors),
        "maximum_same_query_source_minimax_position_lower_bound_mm":max(bounds),"median_bound_mm":float(np.median(bounds)),
        "scope":"rigid serial chain in fixed scene coordinates with only the two indicated sources, identical support/query public kinematics, hidden installation and joint offsets, no absolute joint feedback or external base registration. This is a synthetic exact example, not an observed bound for a real machine."})
    print("gauge example",max(errors),np.median(bounds))
if __name__=="__main__":main()
