"""Independently reconstruct zero-payload Shapley signs from POE parameters and encoded joints."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from witness import HERE,ROOT,DATA,scene_ids

def quat(q):return R.from_quat(q,scalar_first=True).as_matrix()

def chain(q,a,o,p0,r0):
    n=len(q);cur=np.broadcast_to(np.eye(3),(n,3,3)).copy();v=np.zeros((n,3))
    for j in range(6):
        r=R.from_rotvec(q[:,j,None]*a[j][None]).as_matrix()
        t=o[j]-(r@o[j]);v+=np.einsum('nij,nj->ni',cur,t)
        cur=cur@r
    return (cur@p0)+v,cur@r0

def one(sid):
    cfg=json.loads((DATA/'scenes'/(sid+'.json')).read_bytes());model=cfg['robot_model']
    desc=json.loads((DATA/'nominal_native'/(model+'.json')).read_bytes())
    a=np.asarray(desc['joint_axes_at_zero']);o=np.asarray(desc['joint_origins_at_zero_mm'])
    p0=np.asarray(desc['nominal_tcp_at_zero_position_mm']);r0=quat(desc['nominal_tcp_at_zero_wxyz'])
    with np.load(DATA/'fast_cache'/(sid+'.npz'),allow_pickle=False) as z:
        names=z['fields'].tolist();raw=z['values'][(z['mass']==0)&(z['repeat']==0)]
        q=np.deg2rad(raw[:,[names.index('joint_angle_ideal_'+str(j)+'_deg') for j in range(1,7)]])
        nom_t=np.asarray(cfg['nominal_base_position_scene_mm']);nom_r=quat(cfg['nominal_base_quaternion_wxyz'])
        rot=R.from_euler('xyz',cfg['installation_euler_scene_deg'],degrees=True).as_matrix();actual_r=rot@nom_r
        tr=np.asarray(cfg['installation_translation_scene_mm']);bias=np.deg2rad(cfg['joint_offset_deg'])
        pp,rr=chain(q,a,o,p0,r0);pq,rq=chain(q+bias,a,o,p0,r0)
        dw=lambda r,p,t:p@r.T+t
        t0,t1,t2,t3=dw(nom_r,pp,nom_t),dw(actual_r,pp,nom_t+tr),dw(nom_r,pq,nom_t),dw(actual_r,pq,nom_t+tr)
        assert len(q)==200
        rz=nom_r@rr
        ar=[R.from_matrix(x@np.swapaxes(rz,1,2)).as_rotvec(degrees=True) for x in (rz,actual_r@rr,nom_r@rq,actual_r@rq)]
        stack=[np.r_[np.zeros(1)]]
        parts=np.stack([np.column_stack([.5*(t1-t0+t3-t2),.5*(ar[1]+ar[3]-ar[2])]),np.column_stack([.5*(t2-t0+t3-t1),.5*(ar[2]+ar[3]-ar[1])])],axis=1)
        lab=np.stack([raw[:,[names.index(k+'_error_'+s+'_'+axis+unit) for k,unit in [('position','_mm'),('orientation','_deg')] for axis in 'xyz']] for s in ('installation','joint')],axis=1)
        err=parts-lab;reversed=parts+lab
        sig=np.abs(lab)>np.array([.001]*3+[.0001]*3)
        return model,len(q),np.square(err).sum(0),np.square(reversed).sum(0),np.abs(err).max(0),sig.sum(0),((parts*lab>0)&sig).sum(0)
def main():
    ids=scene_ids('development');n=0;ss=np.zeros((2,6));neg=ss.copy();mx=ss.copy();den=ss.copy();agree=ss.copy()
    with ProcessPoolExecutor(max_workers=16) as ex:
        for model,k,s,rev,w,d,g in ex.map(one,ids,chunksize=2):n+=k;ss+=s;neg+=rev;mx=np.maximum(mx,w);den+=d;agree+=g
    rmse=lambda x:np.sqrt(x.reshape(2,2,3).sum(2)/n).tolist()
    out=dict(installations=len(ids),poses_no_load=n,source_order=['installation','joint'],domain_order=['position_mm','orientation_deg'],
             positive_direction_vector_rmse=rmse(ss),inverted_direction_vector_rmse=rmse(neg),maximum_component_difference=mx.tolist(),
             archived_and_reconstructed_same_sign_fraction=(agree/den).tolist(),sign_eligible_axes=den.astype(int).tolist(),
             rule='Rigid POE q+b, active left-rotation about the mounting origin, positive world translation. Each component uses averaged two possible source orders at zero payload. Common orientation error uses log(R_actual R_target^T). Sign fraction excludes archived axes with abs(value)<=0.001 mm or 0.0001 deg.')
    (HERE/'known_source_signs.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()

