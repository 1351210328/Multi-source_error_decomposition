"""Multi-output conditional regression for remaining smooth TCP measurement fields.

Each PSD hypothesis adds a covariance to the shared inverse problem. Only support
residuals are used for evidence weights. The same weights mix all source heads.
"""
import torch
from torch.nn import functional as F

def features(p, rotation, joint, nominal_gap, support_count):
    radius = max(support_count,1)
    center = p[:radius].mean(0)
    local = p-center
    # Rigid, affine, and quadratic metrology residuals in the declared output frame.
    ii,jj = torch.triu_indices(3,3,device=p.device)
    poly = local[:,ii]*local[:,jj]
    return [torch.cat((torch.ones_like(p[:,:1]),local,poly),1),
            torch.cat((rotation.flatten(1),joint.sin(),joint.cos()),1),
            nominal_gap]

def evidence_update(A, prior_mean, prior_std, mean, y, keep, base_kernel,
                    extras, channel_scale, noise_var, logits):
    """Exact GP marginal likelihood for each fixed latent observation kernel."""
    si,di=keep.bool().nonzero(as_tuple=True)
    H=A[si,di,:].double()
    weighted=H*prior_std.double()
    dim_mask=(di[:,None]==di[None,:]).double()
    error=(y[si,di]-mean[si,di]).double()-H@prior_mean.double()
    kernels=base_kernel.double()*channel_scale.double().square()[None,:,None]
    basis=F.one_hot(di,6).double()
    xs=kernels[:,di,si]
    extra_cov=[b.double()@b[:keep.size(0)].double().T for b in extras]
    # A scene can contain measurements in one or more output coordinates.
    # Extra smooth terms act on position. Angular sources retain their own prior.
    position=(di<3).double()[None,:]
    smooth=extra_cov[0][:,si]*position
    harmonic=extra_cov[1][:,si]*position
    gap=extra_cov[2][:,si]*position
    tiny=1e-6
    designs=[xs, .07*xs+12*smooth, .06*xs+12*smooth+1.5*harmonic,
             .06*xs+12*smooth+1.5*harmonic+gap]
    post_theta=[]; post_res=[]; scores=[]
    for i,kx in enumerate(designs):
        V=kx[si]*dim_mask+weighted@weighted.T+torch.diag(noise_var.double()+(0 if i==0 else .018)+tiny)
        L=torch.linalg.cholesky((V+V.T)*.5)
        alpha=torch.cholesky_solve(error[:,None],L).squeeze(1)
        post_theta.append(prior_mean.double()+prior_std.double()*(weighted.T@alpha))
        post_res.append(mean.double()+(kx*alpha)@basis)
        # Per-observation predictive evidence, with regularization for finite support.
        scores.append(-(error@alpha+2*torch.log(torch.diag(L)).sum())/2)
    weights=torch.softmax(torch.stack(scores)/4+logits.double(),0)
    return (torch.einsum('k,kj->j',weights,torch.stack(post_theta)).to(mean),
            torch.einsum('k,knj->nj',weights,torch.stack(post_res)).to(mean), weights.to(mean))
