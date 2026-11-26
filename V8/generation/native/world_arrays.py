"""World-frame labels and permitted observations, indexed by pose, mass and repeated arrival."""
import numpy as np
from scipy.spatial.transform import Rotation
class WorldArrays:
    def __init__(self,q,masses,repeats):
        p,m=len(q),len(masses);n=m*sum(repeats)
        self.values=dict(q_cmd_deg=np.rad2deg(q),masses_kg=np.asarray(masses),repeats=repeats,
            counterfactual_position_mm=np.empty((p,m,8,3)),counterfactual_rotvec_deg=np.empty((p,m,8,3)),
            target_position_mm=np.empty((p,3)),target_quat_wxyz=np.empty((p,4)),actual_quat_wxyz=np.empty((p,m,4)),
            source_position_mm=np.empty((p,m,4,3)),source_orientation_deg=np.empty((p,m,4,3)),unknown_cov_mm2=np.empty((p,m,3,3)),
            observed_position_mm=np.empty((n,3)),row_pose=np.empty(n,'int16'),row_mass=np.empty(n,'int8'),row_repeat=np.empty(n,'int8'))
    def condition(self,pi,mi,positions,angles,pc,rc,mu,cov,target,raw):
        v=self.values
        v['counterfactual_position_mm'][pi,mi]=positions;v['counterfactual_rotvec_deg'][pi,mi]=angles
        v['source_position_mm'][pi,mi]=np.vstack((pc,mu));v['source_orientation_deg'][pi,mi]=np.vstack((rc,np.zeros(3)))
        v['unknown_cov_mm2'][pi,mi]=cov
        v['target_position_mm'][pi]=positions[0]
        for out,idx,state in [('target_quat_wxyz',pi,target),('actual_quat_wxyz',(pi,mi),raw)]:
            quat=Rotation.from_matrix(state[:3,:3]).as_quat()[[3,0,1,2]]
            v[out][idx]=quat if quat[0]>=0 else -quat
    def record(self,row,pi,mi,repeat,absolute):
        v=self.values;v['row_pose'][row]=pi;v['row_mass'][row]=mi;v['row_repeat'][row]=repeat-1;v['observed_position_mm'][row]=absolute
    def save(self,path,translation):
        v=self.values
        v['observed_quat_wxyz']=v['actual_quat_wxyz'][v['row_pose'],v['row_mass']]
        v['nominal_flange_position_mm']=v['target_position_mm'];v['nominal_flange_quat_wxyz']=v['target_quat_wxyz']
        p=v['counterfactual_position_mm'];s=v['source_position_mm'];a=v['source_orientation_deg']
        np.testing.assert_allclose(p[:,:,1::2]-p[:,:,::2],np.broadcast_to(translation,p[:,:,1::2].shape),atol=1e-9,rtol=0)
        np.testing.assert_allclose(s[:,:,:3].sum(2),p[:,:,7]-p[:,:,0],atol=1e-9,rtol=0)
        np.testing.assert_allclose(a[:,:,:3].sum(2),v['counterfactual_rotvec_deg'][:,:,7],atol=1e-9,rtol=0)
        if np.any(a[:,:,0]!=0):raise ArithmeticError('Unexpected angular effect of pure translation')
        if not all(np.isfinite(array).all() for array in v.values()):raise ArithmeticError('Nonfinite generated labels')
        np.savez_compressed(path,**v)

