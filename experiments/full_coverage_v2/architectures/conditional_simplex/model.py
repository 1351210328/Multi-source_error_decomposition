"""Source-preserving pose-group risk fusion, initialized from the certified v012 release."""
import torch
from physical_model import SceneModel as PhysicalModel
from release_mixture import SceneModel as ReleaseMixture
from release_mixture import canonical_support, coverage_by_query, support_identity
from geometry import quat_rot
from support_layout import as_query, pose_groups
from cached_connection import CachedConnectionPrior
from conditional_risk import RiskFusion
from local_residual import LocalResidual


class SceneModel(ReleaseMixture):
    def __init__(self,width=48,nonlinear=True,tangent=True,robust=True,evidence=True,
                 residual_mode="risk",local_expert=True):
        super().__init__(width=width,nonlinear=nonlinear,tangent=tangent,robust=robust,
                         evidence=evidence,residual_mode=residual_mode)
        self.direct=CachedConnectionPrior()
        self.local_expert=local_expert
        self.local=LocalResidual()
        self.fusion=RiskFusion(with_residual=local_expert)
        if not local_expert:
            self.local.requires_grad_(False)
            self.fusion.prior_residual_logit.requires_grad_(False)
            self.fusion.local_logit.requires_grad_(False)

    def _experts(self,inputs,full=None):
        count=len(inputs["support"])
        conn=None if full is None else full["connection"]
        direct,conn=self.direct.evaluate(inputs,conn)
        local=None if full is None else full["local"]
        if self.local_expert:
            if local is None:
                local=self.local.fit(inputs,direct,conn)
            residual=self.local.query(inputs["query"],inputs["scene"],local)
        else:
            residual=torch.zeros_like(direct[count:])
        return direct[count:],residual,{"connection":conn,"local":local}

    @torch.no_grad()
    def _crossfit(self,inputs,groups):
        support=inputs["support"]
        occupied={r["load_group"] for r in support}
        inputs=dict(inputs,load_groups={g:inputs["load_groups"][g] for g in occupied})
        summary=[]
        for fold in range(3):
            held_groups=groups[fold::3]
            held=[i for group in held_groups for i in group]
            remove=set(held)
            split=dict(inputs,support=[row for i,row in enumerate(support) if i not in remove],
                       query=[as_query(support[i]) for i in held])
            p=PhysicalModel.forward(self,split)["total"][:,:3]
            direct,local,_=self._experts(split)
            y=p.new_tensor([support[i]["total_position_error_mm"] for i in held])
            observed=y-p
            columns=torch.stack((direct-p,local),2)
            h=columns.transpose(1,2)@columns/3.
            b=(columns*observed[:,:,None]).mean(1)
            marginal=torch.stack((observed.abs().mean(1),(y-direct).abs().mean(1)),1)
            # Group energies in mm² set the scale of the prior and robust loss.
            energy=(observed.square().mean(1)+(y-direct).square().mean(1))/2
            x=self.local.coordinates(split["query"],inputs["scene"])
            offset=0
            for group in held_groups:
                sl=slice(offset,offset+len(group))
                summary.append(tuple(v[sl].mean(0) for v in (x,h,b,marginal,energy)))
                offset+=len(group)
        return tuple(torch.stack(v) for v in zip(*summary))

    def _cache_identity(self,inputs):
        return (id(self),tuple(p._version for p in self.parameters()),support_identity(inputs))

    @torch.no_grad()
    def prepare_training_support(self,inputs):
        """Cache detached OOF moments over query chunks until the next optimizer update."""
        return self._make_cache(inputs,cache_main=False)

    @torch.no_grad()
    def condition(self,inputs):
        if self.training:
            raise RuntimeError("Use prepare_training_support for detached training OOF summaries")
        return self._make_cache(inputs,cache_main=True)

    def _make_cache(self,inputs,cache_main):
        public=canonical_support(inputs)
        groups=pose_groups(public["support"])
        # Query-only group data must not affect any support statistic or cache entry.
        used={r["load_group"] for r in public["support"]}
        layout=dict(public,query=[],load_groups={g:public["load_groups"][g] for g in used})
        proof=None
        main=None
        if self.evidence and len(groups)>=3:
            proof=self._crossfit(layout,groups)
            if cache_main:
                _,_,main=self._experts(layout)
        return {"identity":self._cache_identity(public),"group_count":len(groups),"proof":proof,
                "full":main,"training":self.training}

    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        inputs=canonical_support(inputs)
        if support_cache is not None:
            if support_cache["identity"]!=self._cache_identity(inputs) or support_cache["training"]!=self.training:
                raise ValueError("Stale or mismatched support evidence cache")
        output=PhysicalModel.forward(self,inputs,return_diagnostics)
        if not self.evidence or not inputs["support"] or not inputs["query"]:
            return output
        cover=coverage_by_query(inputs)
        if all(v==1. for v in cover):
            if return_diagnostics:
                output["diagnostics"].update(direct_weight=0.,corrected_unknown_mm=0.)
            return output
        if support_cache is None:
            groups=pose_groups(inputs["support"]);count=len(groups)
            proof=self._crossfit(inputs,groups) if count>=3 else None
            full=None
        else:
            proof=support_cache["proof"];count=support_cache["group_count"];full=support_cache["full"]
        if proof is None:
            if return_diagnostics:
                output["diagnostics"].update(risk_groups=count,direct_weight=0.)
            return output
        direct,residual,_=self._experts(inputs,full)
        cap=direct.new_tensor(cover).neg().add(1.).clamp(0,1)
        # Use consistent detached geometry for local evidence retrieval while
        # kernel lengths receive ordinary gradients through residual prediction.
        x=self.local.coordinates(inputs["query"],inputs["scene"]).detach()
        temperature=self.log_evidence_temperature.exp().clamp(.1,5.)
        weights,neff,marginal=self.fusion(proof,x,cap,temperature)
        beta,eta=weights.unbind(1)
        difference=beta[:,None]*(direct-output["total"][:,:3])+eta[:,None]*residual
        c=inputs["scene"]["coordinate_system"]
        ref=c.get("installation_parameter_reference")
        transfer=torch.zeros_like(difference)
        if c["output_frame"]=="actual_base" and ref is not None:
            nominal=quat_rot(difference.new_tensor(ref["nominal_base_orientation_wxyz"]))
            measured=output["completion"]["scene"]["installation_rotation_wxyz"]["estimate"]
            rot=nominal.T@quat_rot(measured)@nominal
            transfer=.5*(difference-difference@rot.T)
        zero=torch.zeros_like(difference)
        correction=torch.stack((transfer,zero,zero,difference-transfer),1)
        output["parts"]=output["parts"]+torch.cat((correction,torch.zeros_like(correction)),2)
        output["total"]=output["parts"].sum(1)
        if return_diagnostics:
            output["diagnostics"].update(risk_groups=count,physical_risk_mm=float(marginal[0]),
                direct_risk_mm=float(marginal[1]),direct_weight=float(beta.mean()),
                direct_weight_per_query=beta.detach().tolist(),local_residual_weight_per_query=eta.detach().tolist(),
                known_fraction=float(1-cap.mean()),effective_risk_pose_count=neff.detach().tolist(),
                corrected_unknown_mm=float((difference-transfer).norm(dim=1).mean()))
        return output

