"""Expose the unchanged released robust linear solve and its coefficients for query chunks."""
import torch
from direct_geometry import RobustConnectionPrior, link_features


class CachedConnectionPrior(RobustConnectionPrior):
    def design(self,inputs):
        ref=self.log_ridge.double()
        B,G=link_features(inputs,ref)
        n=len(inputs['support'])
        rows=inputs['support']+inputs['query']
        pos=ref.new_tensor([r['target_pose']['position_mm'] for r in rows])/1000
        centered=pos-pos[:max(n,1)].mean(0)
        identity=torch.eye(3,device=ref.device,dtype=ref.dtype)
        affine=torch.einsum('ij,nk->nijk',identity,centered).flatten(2)
        D=torch.cat((B,self.log_flex.double().clamp(-6,2).exp()*G,self.log_affine.double().clamp(-6,2).exp()*affine),dim=-1)
        return D

    def fit_design(self,inputs,D,support_mean_mm=None):
        ref=self.log_ridge.double()
        n=len(inputs['support'])
        if not n:
            return {'beta':ref.new_zeros(D.shape[-1]), 'support_weights':ref.new_zeros(0), 'scale_mm':ref.new_zeros(())}
        y=ref.new_tensor([r['total_position_error_mm'] for r in inputs['support']])
        if support_mean_mm is not None:y=y-support_mean_mm[:n].double()
        # Work in support space only when observations are fewer than coefficients.
        X=D[:n].flatten(0,1)
        ridge=self.log_ridge.double().clamp(-12,4).exp()
        cutoff=self.log_cutoff.double().clamp(-3,3).exp()
        weights=torch.ones(n,device=ref.device,dtype=ref.dtype); scale=ref.new_tensor(1.)
        # Detaching the influence function treats IRLS as fixed robust weights in backward
        # only if the caller explicitly wraps in no_grad. Default retains the complete graph.
        for k in range(self.iterations):
            wr=weights.repeat_interleave(3)
            if X.shape[0]<=X.shape[1]:
                K=X@X.T+torch.diag(ridge/wr)
                beta=X.T@torch.linalg.solve(K,y.flatten())
            else:
                K=X.T@(wr[:,None]*X)+ridge*torch.eye(X.size(1),device=ref.device,dtype=ref.dtype)
                beta=torch.linalg.solve(K,X.T@(wr*y.flatten()))
            e=y-D[:n]@beta
            magnitude=e.square().mean(-1).clamp_min(1e-24).sqrt()
            # Median interpolation is symmetric under arbitrary support reorderings.
            scale=(torch.quantile(magnitude,.5)/.889).clamp_min(.001)
            if k+1<self.iterations:weights=(cutoff*scale/magnitude).clamp(max=1,min=1e-6)
        return {'beta':beta, 'support_weights':weights, 'scale_mm':scale}

    def evaluate(self,inputs,state=None):
        design=self.design(inputs)
        if state is None:
            state=self.fit_design(inputs,design)
        y=(design@state['beta']).to(self.log_ridge.dtype)
        return y,state
