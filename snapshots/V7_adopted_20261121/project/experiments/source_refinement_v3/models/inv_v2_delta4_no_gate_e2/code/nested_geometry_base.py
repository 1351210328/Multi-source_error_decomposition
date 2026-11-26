"""Release-anchored pose-group validation of block empirical Bayes and local geometry updates."""
import math
import torch
from cached_connection import CachedConnectionPrior
from geometry import quat_rot
from geometry_prior import GeometryPrior
from local_residual import LocalResidual
from nested_evidence import NestedEvidence, LEVELS
from physical_model import SceneModel as Physical
from release_mixture import SceneModel as Release
from release_mixture import canonical_support,coverage_by_query,support_identity
from support_layout import as_query,pose_groups


class SceneModel(Release):
    def __init__(self,width=48,nonlinear=True,tangent=True,robust=True,evidence=True,
                 residual_mode="risk",freeze_anchor_geometry=True):
        super().__init__(width=width,nonlinear=nonlinear,tangent=tangent,robust=robust,
                         evidence=evidence,residual_mode=residual_mode)
        self.direct=CachedConnectionPrior()
        if freeze_anchor_geometry:
            self.direct.requires_grad_(False)
        self.block_prior=GeometryPrior()
        self.local=LocalResidual()
        self.nested_gate=NestedEvidence()

    def _bank(self,inputs,cache=None):
        n=len(inputs["support"])
        geom=None if cache is None else cache["geometry"]
        direct,alternate,geom=self.block_prior.run(self.direct,inputs,geom)
        if cache is None:
            local=self.local.fit(inputs,direct,geom[0])
        else:
            local=cache["local"]
        u=self.local.query(inputs["query"],inputs["scene"],local)
        return direct[n:],torch.stack((alternate[n:]-direct[n:],u),1),{"geometry":geom,"local":local}

    @torch.no_grad()
    def _crossfit(self,public,groups):
        s=public["support"]
        used={r["load_group"] for r in s}
        layout=dict(public,load_groups={g:public["load_groups"][g] for g in used})
        marginal,gain,movement=[],[],[]
        for fold in range(3):
            selected=groups[fold::3]
            idx=[i for g in selected for i in g];taken=set(idx)
            data=dict(layout,support=[r for i,r in enumerate(s) if i not in taken],query=[as_query(s[i]) for i in idx])
            p=Physical.forward(self,data)["total"][:,:3]
            d,steps,_=self._bank(data)
            y=p.new_tensor([s[i]["total_position_error_mm"] for i in idx])
            err=torch.stack(((p-y).abs().mean(1),(d-y).abs().mean(1)),1)
            dz=d-y
            levels=d.new_tensor(LEVELS)
            displacement=steps[:,:,None,:]*levels[None,None,:,None]
            # Smooth axis MAE in mm, evaluated on truly held groups. The common
            # smoothing width is fixed in physical units and never reads a query.
            loss=lambda x:torch.sqrt(x.square()+1e-6).mean(-1)
            improve=loss(dz)[:,None,None]-loss(dz[:,None,None,:]+displacement)
            size=displacement.abs().mean(-1)
            start=0
            for g in selected:
                sl=slice(start,start+len(g))
                marginal.append(err[sl].mean(0));gain.append(improve[sl].mean(0))
                movement.append(size[sl].mean(0));start+=len(g)
        return torch.stack(marginal).mean(0),torch.stack(gain),torch.stack(movement)

    def _fingerprint(self,public):
        return (id(self),tuple(p._version for p in self.parameters()),support_identity(public),self.training)

    @torch.no_grad()
    def _cache(self,inputs,main):
        public=canonical_support(inputs);groups=pose_groups(public["support"])
        used={r["load_group"] for r in public["support"]}
        layout=dict(public,query=[],load_groups={g:public["load_groups"][g] for g in used})
        enough=self.evidence and len(groups)>=3
        terms=self._crossfit(layout,groups) if enough else None
        cache=self._bank(layout)[2] if enough and main else None
        return {"fingerprint":self._fingerprint(public),"moments":terms,"main":cache,"count":len(groups)}

    def prepare_training_support(self,inputs):
        return self._cache(inputs,False)

    def condition(self,inputs):
        if self.training:raise RuntimeError("Use prepare_training_support during optimization")
        return self._cache(inputs,True)

    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        inputs=canonical_support(inputs)
        if support_cache is not None and support_cache["fingerprint"]!=self._fingerprint(inputs):
            raise ValueError("Stale or mismatched support evidence")
        out=Physical.forward(self,inputs,return_diagnostics)
        if not self.evidence or not inputs["support"] or not inputs["query"]:
            return out
        cover=coverage_by_query(inputs)
        if all(v==1. for v in cover):
            if return_diagnostics:out["diagnostics"].update(direct_weight=0.,geometry_update_weights=[0.,0.])
            return out
        if support_cache is None:
            groups=pose_groups(inputs["support"]);count=len(groups)
            moments=self._crossfit(inputs,groups) if count>=3 else None
            main=None
        else:
            count=support_cache["count"];moments=support_cache["moments"];main=support_cache["main"]
        if moments is None:
            if return_diagnostics:out["diagnostics"].update(risk_groups=count,direct_weight=0.,geometry_update_weights=[0.,0.])
            return out
        # Keep the published predictor exactly nested. Alternative innovations
        # act only inside its geometry share and must defeat D under held poses.
        marginal,gains,movement=moments
        amount,info=self.nested_gate(gains,movement)
        direct,steps,state=self._bank(inputs,main)
        coverage=direct.new_tensor(cover)[:,None]
        t=self.log_evidence_temperature.exp().clamp(.1,5.)
        odds=t*math.sqrt(count)*torch.log((marginal[0]+.001)/(marginal[1]+.001))
        beta=(1-coverage)*torch.sigmoid(odds)
        increment=(steps*amount[None,:,None]).sum(1)
        delta=beta*(direct-out["total"][:,:3])+beta*increment
        coords=inputs["scene"]["coordinate_system"]
        ref=coords.get("installation_parameter_reference")
        transfer=torch.zeros_like(delta)
        if coords["output_frame"]=="actual_base" and ref is not None:
            rot=quat_rot(delta.new_tensor(ref["nominal_base_orientation_wxyz"]))
            fitted=out["completion"]["scene"]["installation_rotation_wxyz"]["estimate"]
            rot=rot.T@quat_rot(fitted)@rot
            transfer=.5*(delta-delta@rot.T)
        zeros=torch.zeros_like(delta)
        pc=torch.stack((transfer,zeros,zeros,delta-transfer),1)
        out["parts"]=out["parts"]+torch.cat((pc,torch.zeros_like(pc)),2)
        out["total"]=out["parts"].sum(1)
        if return_diagnostics:
            scales=state["geometry"][2]
            out["diagnostics"].update(risk_groups=count,physical_risk_mm=float(marginal[0]),
                direct_risk_mm=float(marginal[1]),direct_weight=float(beta.mean()),
                direct_weight_per_query=beta.flatten().detach().tolist(),
                geometry_update_weights=amount.detach().tolist(),geometry_evidence=info,
                geometry_block_scales=None if scales is None else scales.detach().tolist(),
                known_fraction=float(coverage.mean()),corrected_unknown_mm=float((delta-transfer).norm(dim=1).mean()))
        return out

