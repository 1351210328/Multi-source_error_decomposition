"""One-sided correction of an estimated latent field towards its learned amplitude envelope."""
import numpy as np
from .. import mix

def amount(u,delta,b):
    # When an obstacle lies between the proposed point and the envelope, stop at the obstacle.
    hi=np.maximum(0.,u-b);lo=np.maximum(0.,-b-u)
    return -np.minimum(np.maximum(0.,-delta),hi)+np.minimum(np.maximum(0.,delta),lo)

def amplitude(net,packed):
    feature=np.array([1.,np.log(packed['reach']/1000),np.log(packed['rating'])])
    return np.exp(np.clip(feature@net.bound_coef.numpy(),-7,7))
def correction(net,p,base,policy):
    if not mix.eligible(p):return base,None
    pred,cv,g=mix.evidence(net,p,base);w,risk=mix.weights(cv,g,pred,policy['scheme'])
    proposal=np.einsum('ma,mna->na',w,pred-pred[:1])
    bound=amplitude(net,p)*policy['envelope_scale']
    u=base['parts'][:,3,:3].numpy();d=amount(u,proposal,bound)
    # Optional risk allocation. A pure projection part can correct a biased base estimator
    # even where the total expert nominates no admissible step.
    if policy.get('contraction',0)>0:
        cap=np.clip(u,-bound,bound)-u
        d=(1-policy['contraction'])*d+policy['contraction']*cap
    if not np.any(d):return base,None
    parts=base['parts'].clone();total=base['total'].clone()
    parts[:,3,:3]+=total.new_tensor(d);total[:,:3]=parts[:,:,:3].sum(1)
    return dict(base,parts=parts,total=total),{'changed_axes':int(np.count_nonzero(d))}

