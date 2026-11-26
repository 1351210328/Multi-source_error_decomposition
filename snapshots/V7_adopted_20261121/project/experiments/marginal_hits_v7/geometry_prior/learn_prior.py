import hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent;ROOT=H.parents[2];sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.data.world_data import scene_ids,open_scene
def one(sid):
 s=open_scene(sid,'train');m=s._model;a=s._cfg
 r=m['reach_reference_mm'];p=m['rated_payload_kg'];uc=1/(r*r*.001*p*9.81)
 rot=Rotation.from_euler('xyz',a['installation_euler_scene_deg'],degrees=True).as_rotvec()*r
 z=np.r_[a['installation_translation_scene_mm'],rot,np.deg2rad(a['joint_offset_deg'])*r,np.array(a['joint_compliance_rad_per_nm'])/uc]
 unknown=s._arrays()['source_position_mean_mm'][:,3,:]
 return np.array([np.log(r/1000),np.log(p)]),z,np.sqrt((unknown**2).mean()),len(unknown)
def main():
 ids=sorted(scene_ids('train'))
 with ProcessPoolExecutor(18) as pool:rows=list(pool.map(one,ids,chunksize=4))
 x,z,u,n=map(np.stack,zip(*rows));h=np.c_[np.ones(len(x)),x]
 mag=np.c_[np.sqrt(np.mean(z[:,:3]**2,1)),np.sqrt(np.mean(z[:,3:6]**2,1)),np.sqrt(np.mean(z[:,6:12]**2,1)),z[:,12:].mean(1),u]
 coef=np.linalg.lstsq(h,np.log(mag),rcond=None)[0];raw=np.exp(h@coef)
 ix=[0]*3+[1]*3+[2]*6+[3]*6
 normalized=z/raw[:,ix];mu=normalized.mean(0);mu[:12]=0
 cov=np.cov((normalized-mu).T);cov=.90*cov+.10*np.diag(np.diag(cov))
 data=dict(coefficients=coef.tolist(),standardized_mean=mu.tolist(),standardized_covariance=cov.tolist(),index=ix,
   unknown_rms_scale=float(np.sqrt(np.mean((u/raw[:,4])**2))),
   train_count=len(ids),physical_train_rows=int(n.sum()),ids_sha=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
   units='mm-equivalent: world translation, installation rotation rad*reach, bias rad*reach, compliance/uc. Continuous log reach/rating covariates only.')
 (H/'prior.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
