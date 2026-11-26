"""Within-pose projected, partially anchored payload inference for fixed workstations."""
import math
import torch
from torch import nn


def exact_pose_cells(support):
    """Use identical six-axis commands modulo whole turns, not spatial neighbors."""
    poses={}
    for i,row in enumerate(support):
        pose=tuple((float(x)+180.)%360.-180. for x in row['command_joint_deg'])
        poses.setdefault(pose,{}).setdefault(row['load_group'],[]).append(i)
    return [poses[k] for k in sorted(poses) if len(poses[k])>=2]


def bounded_solve(H,b,initial):
    """Strictly convex box QP on [0,1]. Active-face solve retains autograd."""
    n=len(initial)
    with torch.no_grad():
        x=initial.detach().clamp(0,1).clone()
        active=torch.zeros(n,device=x.device,dtype=torch.int8)
        for _ in range(12*n+20):
            free=active==0
            g=H@x-b
            direction=torch.zeros_like(x)
            if free.any():direction[free]=torch.linalg.solve(H[free][:,free],-g[free])
            if direction.abs().max() < 1e-11:
                violation=torch.where(active==-1,-g,torch.where(active==1,g,torch.zeros_like(g)))
                if violation.max() < 1e-9:break
                active[violation.argmax()]=0
                continue
            limit=torch.full_like(x,float('inf'))
            inc=free&(direction>1e-12);dec=free&(direction< -1e-12)
            limit[inc]=(1-x[inc])/direction[inc];limit[dec]=-x[dec]/direction[dec]
            step,j=limit.min(0);x=(x+step.clamp(0,1)*direction).clamp(0,1)
            if step<1-1e-11:active[j]=1 if direction[j]>0 else -1
        else:raise RuntimeError('Payload box solve failed its KKT stopping rule')
    bound=(active==1).to(b);free=active==0
    if free.any():
        flexible=torch.linalg.solve(H[free][:,free],(b-H@bound)[free])
        bound=bound.masked_scatter(free,flexible)
    return bound,active


class PairedLoadProjection(nn.Module):
    def __init__(self,mass_precision=1.0,bias_precision=4.0):
        super().__init__()
        self.log_mass_precision=nn.Parameter(torch.tensor(math.log(mass_precision)))
        self.log_bias_precision=nn.Parameter(torch.tensor(math.log(bias_precision)))

    def forward(self,support,fields,groups,unit_response,observed,rating,diagnostics=False):
        cells=exact_pose_cells(support)
        off={'paired_pose_count':0,'paired_load_active':False}
        if not cells:return groups,off
        tokens=sorted({token for pose in cells for token in pose})
        free=[t for t in tokens if not fields[t]['mass_kg']['observed_mask']]
        if not free:return groups,dict(off,paired_pose_count=len(cells))
        lookup={t:j for j,t in enumerate(tokens)}
        response=unit_response.double()
        eye=torch.eye(len(tokens),device=response.device,dtype=response.dtype)
        xyz=torch.eye(3,device=response.device,dtype=response.dtype)
        response_blocks=[];bias_blocks=[];y_blocks=[]
        for pose in cells:
            names=sorted(pose);count=len(names)
            selector=eye[[lookup[t] for t in names]]
            # Equal weight per pose/load cell, then equal total weight for each pose.
            sens=torch.stack([response[pose[t]].mean(0) for t in names])
            y=torch.stack([observed[pose[t]].double().mean(0) for t in names])
            C=(torch.eye(count,device=response.device,dtype=response.dtype)-1/count)/math.sqrt(count)
            X=sens[:,:,None]*selector[:,None,:]
            response_blocks.append(torch.einsum('ij,jdk->idk',C,X).flatten(0,1))
            Z=torch.einsum('jk,ab->jakb',selector,xyz)
            bias_blocks.append(torch.einsum('ij,jakb->iakb',C,Z).reshape(count*3,-1))
            y_blocks.append((C@y).reshape(-1))
        X=torch.cat(response_blocks);Z=torch.cat(bias_blocks);y=torch.cat(y_blocks)
        prior=torch.stack([groups[t][0].double()/rating for t in tokens])
        indices=torch.tensor([lookup[t] for t in free],device=X.device)
        unknown=torch.zeros(len(tokens),device=X.device,dtype=torch.bool);unknown[indices]=True
        # Contributions of hard known anchors are subtracted before solving for hidden masses.
        y=y-X[:,~unknown]@prior[~unknown];X=X[:,unknown];mu=prior[unknown]
        mass_precision=self.log_mass_precision.double().clamp(-10,10).exp()
        bias_precision=self.log_bias_precision.double().clamp(-10,10).exp()
        nuisance=Z.T@Z+bias_precision*torch.eye(Z.size(1),device=Z.device,dtype=Z.dtype)
        cross=X.T@Z
        data_gram=X.T@X-cross@torch.linalg.solve(nuisance,cross.T)
        H=.5*(data_gram+data_gram.T)+mass_precision*torch.eye(len(free),device=X.device,dtype=X.dtype)
        b=X.T@y-cross@torch.linalg.solve(nuisance,Z.T@y)+mass_precision*mu
        result,active=bounded_solve(H,b,mu)
        updated=dict(groups)
        for i,t in enumerate(free):
            old=groups[t];updated[t]=torch.cat(((rating*result[i]).to(old).reshape(1),old[1:]))
        meta={'paired_load_active':True,'paired_pose_count':len(cells),'paired_load_groups':len(tokens),'paired_anchor_count':len(tokens)-len(free)}
        # The profiled data likelihood can have flat directions even when a
        # prior-regularized solution is unique. Certify only data-informed
        # absolute masses on the public completion interface.
        with torch.no_grad():
            projection = torch.linalg.pinv(Z) @ X
            centered = X - Z @ projection
            _, singular, right = torch.linalg.svd(centered, full_matrices=centered.shape[0] < centered.shape[1])
            threshold = max(float(singular[0])*1e-6, 1e-7) if len(singular) else 1e-7
            rank = int((singular > threshold).sum())
            flat = right[rank:].square().sum(0)
            meta["mass_identifiable"] = {token:bool(flat[i] < 1e-5) for i,token in enumerate(free)}
            if diagnostics:
                meta.update(paired_profiled_mass_rank=rank,paired_mass_nullity=len(free)-rank,
                            paired_active_bounds=int((active!=0).sum()),paired_hidden_mass_groups=len(free))
        return updated,meta
