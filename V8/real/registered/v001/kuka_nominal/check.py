"""Compare URDF flange FK to unmeasured controller-command positions on pool/dev only."""
from pathlib import Path
import hashlib
import sys
import json
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from real_data import read_records, frozen_manifest
def vec(x):
    for old,new in [('${pi/2}',str(np.pi/2)),('${-pi/2}',str(-np.pi/2)),('${pi}',str(np.pi)),('${-pi}',str(-np.pi))]: x=x.replace(old,new)
    return np.array([float(v) for v in x.split()])
def trans(j):
    o=j.find('origin');t=np.eye(4);t[:3,3]=1000*vec(o.get('xyz'));t[:3,:3]=Rotation.from_euler('xyz',vec(o.get('rpy'))).as_matrix();return t
def forward(q, path):
    doc=ET.parse(path)
    chain=[j for j in doc.iter('joint') if j.get('type')=='revolute']
    flange=next(j for j in doc.iter('joint') if j.get('name').endswith('-flange'))
    T=np.tile(np.eye(4),(len(q),1,1))
    for i,j in enumerate(chain):
        a=vec(j.find('axis').get('xyz'))
        r=np.tile(np.eye(4),(len(q),1,1));r[:,:3,:3]=Rotation.from_rotvec(np.deg2rad(q[:,i])[:,None]*a).as_matrix()
        T=T@trans(j)@r
    return T@trans(flange)
def assess(path,code):
    rows=read_records()[code]; pools=frozen_manifest()[code]['partitions']; out={}
    x0=np.zeros(9)
    def predict(theta,T):
        return Rotation.from_rotvec(theta[:3]).apply(T[:,:3,3]+T[:,:3,:3]@theta[3:6])+theta[6:]
    for label in ('pool','development'):
        q=np.array([rows[k]['q'] for k in pools[label]])
        p=np.array([rows[k]['p'] for k in pools[label]])
        T=forward(q,path)
        if label=='pool':
            design=np.concatenate([T[:,:3,:3],np.tile(np.eye(3),(len(q),1,1))],axis=-1).reshape(-1,6)
            initial_geometry=np.linalg.lstsq(design,(p-T[:,:3,3]).ravel(),rcond=None)[0]
            result=least_squares(lambda x:(predict(x,T)-p).ravel(),np.r_[np.zeros(3),initial_geometry],loss='soft_l1',f_scale=2)
            x0=result.x
        outputs={'bare_flange':T[:,:3,3],'support_tool_plus_base_xyz':T[:,:3,3]+T[:,:3,:3]@initial_geometry[:3]+initial_geometry[3:],'with_rigid_base_and_tool':predict(x0,T)}
        out[label]={m:{'median':float(np.median(np.linalg.norm(a-p,axis=-1))),'p95':float(np.percentile(np.linalg.norm(a-p,axis=-1),95)),'rms':float(np.sqrt(np.mean(np.sum((a-p)**2,axis=-1))))} for m,a in outputs.items()}
    return {'asset':path.name,'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'code':code,'stats_mm':out,'fitted_rigid_base_rotvec_deg':np.rad2deg(x0[:3]).tolist(),'fitted_tool_from_flange_mm':x0[3:6].tolist(),'fitted_base_xyz_mm':x0[6:].tolist(),'translation_only_parameters':initial_geometry.tolist(),'note':'Only commanded q and commanded position are used. Nominal tool rotation is unobservable in position-only calibration.'}
if __name__=='__main__':
    out=[assess(path,'R2700' if '2700' in path.name else 'R3100' if '3100' in path.name else 'R3330') for path in sorted(Path(__file__).parent.glob('*_macro.xacro'))]
    print(json.dumps(out,indent=1))
