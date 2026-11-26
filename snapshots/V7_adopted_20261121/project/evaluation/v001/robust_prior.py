"""Robust support likelihood; limits high-influence calibration poses, dev only."""
from collections import defaultdict
from candidate_priors import *
def fit(D,y,ns,lam,cut,scale,unit):
    X=D[:ns].reshape(3*ns,-1); z=y[:ns].flatten(); w=np.ones(3*ns)
    for step in range(12):
        normal=X.T@(w[:,None]*X)+np.eye(X.shape[1])*lam
        theta=np.linalg.solve(normal,X.T@(w*z))
        if cut>=999:break
        e=(y[:ns]-D[:ns]@theta)
        if unit==0:
            amp=np.sqrt((e*e).mean(1))
            h=np.median(amp)/.889 if scale<0 else scale
            w=np.repeat(np.minimum(1.,(cut*max(h,.001))/np.maximum(amp,1e-12)),3)
        else:
            amp=np.abs(e);h=np.median(amp,axis=0)/.67449 if scale<0 else np.array([scale]*3)
            w=np.minimum(1.,(cut*np.maximum(h,.001))/np.maximum(amp,1e-12)).ravel()
    return D[ns:]@theta
def execute():
    raw=read_records()['UR5']; m=frozen_manifest()['UR5']; scores=[]
    for seed in SEEDS:
        keys=m['support_order'][str(seed)]+m['partitions']['development']; n=64
        q,p,y=(np.stack([raw[i][key] for i in keys]) for key in ('q','p','y'))
        cols,T=matrices(q,p); M=len(q); I=np.tile(np.eye(3),(M,1,1))
        gap=(T[:,:3,3]-p)
        u=gap
        scale=np.std(u[:n],axis=0).clip(.1);u=(u-u[:n].mean(0))/scale
        def diag_design(a):return np.einsum('nk,nij->nijk',a,I).reshape(M,3,-1)
        def stack(a):return np.concatenate(a,axis=-1)
        variants={'geometry':cols[0],'gap':stack([cols[0],diag_design(u)*.25]),'gap_vector':stack([cols[0],gap[:,:,None]*.5]),'dh_com':stack([cols[0],cols[1]*.08]),'geometry+eccentric':stack([cols[0],cols[2]*.1])}
        for family, D in variants.items():
            for lam in (.00003,.0003,.003):
                for cut in (.5,1.5,999.):
                    for unit in (0,1):
                        out=fit(D,y,n,lam,cut,-1,unit)
                        scores.append({'seed':seed,'family':family,'lam':lam,'cut':cut,'unit':unit,'macro_mae':metrics(y[n:],out)['macro_mae']})
    scores_out=BASE/'logs'/'robust_prior_development.json'
    scores_out.write_text(json.dumps(scores,indent=1)+'\n')
    by=defaultdict(list)
    for x in scores:by[(x['family'],x['lam'],x['cut'],x['unit'])].append(x['macro_mae'])
    for k in sorted(by,key=lambda k:np.mean(by[k]))[:12]:print(k,round(np.mean(by[k]),5),np.round(by[k],3))
if __name__=='__main__':execute()
