"""Independent rigid-motion identity for each nominal six-revolute arm; no training inputs."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT/'experiments/world_sources_v4/data/physical/standard/models'
def rigid(rot=None,xyz=None):
    T=np.eye(4)
    if rot is not None:T[:3,:3]=rot
    if xyz is not None:T[:3,3]=xyz
    return T
def fk(model,q):
    t=np.asarray(model['root_body_to_base_matrix_m'],float).copy()
    for joint,theta in zip(model['joint_frames'],q):
        axis=np.asarray(joint['axis_in_joint_frame'],float)
        p=np.asarray(joint['parent_to_joint_matrix_m'])
        c=np.asarray(joint['child_to_joint_matrix_m'])
        t=t@p@rigid(R.from_rotvec(theta*axis).as_matrix())@np.linalg.inv(c)
    return t@np.asarray(model['last_body_to_tcp_matrix_m'])
def main():
    rng=np.random.default_rng(20261121);scores={}
    for path in sorted(DATA.glob('*.json')):
        m=json.loads(path.read_bytes())
        j=m['joint_frames'][0]
        J=np.array(m['root_body_to_base_matrix_m'])@np.array(j['parent_to_joint_matrix_m'])
        a=J[:3,:3]@np.asarray(j['axis_in_joint_frame'])
        a=a/np.linalg.norm(a);o=J[:3,3];maxpos=0.;maxangle=0.;maxparallel=0.
        for _ in range(96):
            # Algebra does not depend on the choice of nominal workcell world transform.
            W=rigid(R.random(random_state=rng).as_matrix(),rng.uniform(-.2,.2,3))
            q=rng.uniform(-1,1,6);bias=rng.uniform(-.003,.003,6)
            angle=rng.uniform(-.013,.013)
            t=rng.uniform(-.003,.003,3)
            rotor=R.from_rotvec(angle*a).as_matrix()
            physical=rigid(xyz=t)@W@rigid(rotor,(np.eye(3)-rotor)@o)@fk(m,q+bias)
            eff=bias.copy();eff[0]+=angle
            merged=rigid(xyz=t)@W@fk(m,q+eff)
            maxpos=max(maxpos,1000*np.linalg.norm(merged[:3,3]-physical[:3,3]))
            maxangle=max(maxangle,R.from_matrix(merged[:3,:3].T@physical[:3,:3]).magnitude()*180/np.pi)
            # A rotation about a parallel axis through the base origin changes the intercept.
            t2=t+W[:3,:3]@((rotor-np.eye(3))@o)
            around_origin=rigid(xyz=t)@W@rigid(rotor)@fk(m,q+bias)
            adjusted=rigid(xyz=t2)@W@fk(m,q+eff)
            maxparallel=max(maxparallel,1000*np.linalg.norm(around_origin[:3,3]-adjusted[:3,3]))
        if max(maxpos,maxangle,maxparallel)>1e-7:raise ArithmeticError(path)
        scores[path.stem]=dict(mm=maxpos,deg=maxangle,parallel_adjusted_mm=maxparallel,first_axis_in_base=a.tolist(),axis_origin_mm=(o*1000).tolist())
    assert len(scores)==43
    (HERE/'gauge.json').write_text(json.dumps({'scope':'Nominal CAD-only algebra; 96 trials each, position mm/rotation degrees, arbitrary world orientations, all six offsets nonzero. Separate parallel-axis translation check. No original observations or learned parameters used.','models':scores},indent=2))
    print(len(scores)*96,max(a['mm'] for a in scores.values()),max(a['deg'] for a in scores.values()),flush=True)
if __name__=='__main__':main()

