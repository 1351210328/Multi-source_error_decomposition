from __future__ import annotations
import copy, csv, json, hashlib, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
V531=ROOT/'docs'/'geu_v5_3_1'
sys.path[:0]=[str(V531)]
from parameterized_cases import ge_case, load_protocol, protocol_parameters, protocol_sha256
from parameter_calibration_v531 import read_real, load_ur5_case
from field_sampling import sample
from geu_v5.installation import MODES
from random_field import Field
from observations import labels
from geometry import geometry_scales
import geometry as _geometry
_geometry.ALPHAS=(1e-4,1.5e-3)
_geometry.BETAS=(3e-5,5e-4)

REQUIRED=('sG','sE','pc','A0_mm2','sigma_phi_rad')

def load_config(path):
    cfg=load_protocol(path)
    p=cfg['parameters']
    if 'r_length' not in p:
        p['r_length']=list(cfg['R']['length'])
    for key in ('r_reference_length_m','r_size_clip_min','r_size_clip_max'):
        if key not in p: raise ValueError(f'missing {key}')
    return cfg

def clone_with_outer(seed,sG,sE):
    cfg=copy.deepcopy(seed); p=cfg['parameters']
    p['alpha']=float(seed['parameters']['alpha'])*float(sG)
    p['beta_rad']=float(seed['parameters']['beta_rad'])*float(sG)
    p['dref_rad']=float(seed['parameters']['dref_rad'])*float(sE)
    p['sG']=float(sG); p['sE']=float(sE)
    return cfg

def sigma_from_energy(A_mm2, lever_m2, sigma_phi):
    rot=2.0*float(sigma_phi)**2*float(lever_m2)*1e6
    remaining=max(float(A_mm2)-rot,1e-12)
    return float(np.sqrt(remaining/3.0))

def attach_covariances(cfg, mapping):
    p=cfg['parameters']; p['r_rotation_rad']=float(mapping['sigma_phi_rad'])
    p['r_covariance_by_model']=mapping['covariance_by_model']
    p['r_amplitude_mapping']='A_R=min(A0,pc/(1-pc)*D_r), sigma_p solved from TCP lever-arm design energy'
    return cfg

def field_for(case,q,cfg,model_label):
    p=cfg['parameters']; by=p['r_covariance_by_model']
    item=by[model_label]
    sigma=np.asarray([float(item['sigma_translation_mm'])]*3+[float(item['sigma_rotation_rad'])]*3)
    spec=Field('matern32',tuple(p['r_length']),tuple(map(tuple,np.diag(sigma*sigma))),
               cfg["R"].get("repeat_shared_fraction", 0))
    return sample(q,case.limits,MODES,spec,global_seed=int(p.get('field_seed',53200)),representative=case.signature,slot=case.slot)

def evaluate_ur5(cfg, q=None):
    case=load_ur5_case(0)
    if q is None: q,_=read_real()
    t00,g,e,diag,states=ge_case(case,q,cfg,return_states=True)
    r=field_for(case,q,cfg,case.model)
    truth,poses=labels(t00,g,e,r)
    nominal=states[:,:,0,:3,3]
    vals=poses[:,:,:,:3,3]-nominal[:,:,None,:]
    n=np.linalg.norm(vals,axis=-1).reshape(-1)*1000.0
    stat={'RMS':float(np.sqrt(np.mean(n*n))),'P50':float(np.percentile(n,50)),'P90':float(np.percentile(n,90)),'P95':float(np.percentile(n,95))}
    diag.update({f'{k}_mm':v for k,v in stat.items()})
    diag['solver_status']=diag.get('status','FAIL')
    return stat,diag

def real_loss(stat,target):
    w={'RMS':.4,'P50':.2,'P90':.2,'P95':.2}
    return float(sum(w[k]*np.log(stat[k]/target[k])**2 for k in w))
