"""One shared low-dimensional continuous prior, with strict held-out-model diagnostics."""
from pathlib import Path
import hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import nnls
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent))
import train as original
from experiments.world_sources_v4.data.world_data import open_scene,scene_ids

def sample(sid):
    gram,rhs,model,amp,beta,n,strength=original.fit_scene(sid)
    scene=open_scene(sid,'train')
    nominal=scene._model
    x=np.log([strength,nominal['reach_reference_mm']/1000,nominal['rated_payload_kg']])
    return gram,rhs,model,amp,beta,n,x

def fit(grams,rhs,amps,betas,x,n,cases):
    gram=grams[cases].sum(0);rhs=rhs[cases].sum(0);X=x[cases]
    L=np.linalg.cholesky(gram+np.eye(len(gram))*np.trace(gram)/len(gram)*1e-7)
    w,_=nnls(L.T,np.linalg.solve(L,rhs),maxiter=10000)
    ctr=X.mean(0);sd=np.maximum(X.std(0),1e-9)
    h=np.c_[np.ones(len(X)),(X-ctr)/sd]
    design=np.repeat(h,3,0);y=np.log(amps[cases].ravel())
    coef=np.linalg.solve(design.T@design+np.diag([0,.01,.01,.01]),design.T@y)
    return dict(scene_count=len(X),rows=int(n[cases].sum()),standard_center=ctr.tolist(),standard_scale=sd.tolist(),
                coef=coef.tolist(),sigma_log_amp=float((y-design@coef).std()),beta_sd=float(np.sqrt(np.mean(betas[cases]**2))),
                pose_covariance_terms=[[a,b,float(v)] for (a,b),v in zip(original.TERMS,w) if v>1e-9])
def main():
    ids=sorted(scene_ids('train'))
    with ProcessPoolExecutor(19) as pool: items=list(pool.map(sample,ids,chunksize=3))
    gram,rhs,models,amps,beta,n,x=map(np.stack,zip(*items))
    pooled=fit(gram,rhs,amps,beta,x,n,np.ones(len(x),bool));reduced={}
    for name in sorted(set(models)):
        reduced[name]=fit(gram,rhs,amps,beta,x,n,models!=name)
    doc=dict(training_ids_hash=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
             inference_inputs=['log of observed installation/joint displacement scale','log nominal reach in m','log rated payload in kg'],
             deployed_prior=pooled,heldout_model_training_folds=reduced,
             mathematical_family='ridge-stabilized three-variable log-linear amplitude mean; one global log-amplitude variance and mass-slope variance, positive semidefinite pose kernel; no categorical model identity in the prediction formula')
    (H/'continuous_priors.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(len(ids),len(reduced),pooled,flush=True)
if __name__=='__main__':main()
