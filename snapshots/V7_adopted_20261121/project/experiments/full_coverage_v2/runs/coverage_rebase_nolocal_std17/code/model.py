"""A coverage- and support-conditioned geometry expert refitted by block empirical Bayes."""
import torch
from nested_geometry_base import SceneModel as NestedGeometry
from release_mixture import coverage_by_query
from support_layout import pose_groups


class SceneModel(NestedGeometry):
    def __init__(self,width=48,nonlinear=True,tangent=True,robust=True,evidence=True,
                 residual_mode="risk",freeze_anchor_geometry=True,residual_expert=True):
        super().__init__(width=width,nonlinear=nonlinear,tangent=tangent,robust=robust,
                         evidence=evidence,residual_mode=residual_mode,freeze_anchor_geometry=freeze_anchor_geometry)
        self.residual_expert=residual_expert
        if not residual_expert:
            self.local.requires_grad_(False)
            self.nested_gate.requires_grad_(False)

    @staticmethod
    def _shares(inputs,rows,ng,ref):
        # Six joints, two independent pose contrasts per joint for full replacement.
        # Three-fold evidence and at least 3 distinct poses are separately required.
        strength=max(0.,min(1.,(ng-2)/12.))
        if not rows:return ref.new_empty((0,1))
        known=coverage_by_query(dict(inputs,query=rows))
        return (1-ref.new_tensor(known)[:,None])*strength

    def _bank(self,inputs,cache=None):
        n=len(inputs["support"])
        geom=None if cache is None else cache["geometry"]
        direct,alternate,geom=self.block_prior.run(self.direct,inputs,geom)
        ng=len(pose_groups(inputs["support"])) if cache is None else cache["pose_count"]
        rows=inputs["support"]+inputs["query"]
        share=self._shares(inputs,rows,ng,direct)
        # lerp gives the empirical-Bayes geometry at share=1 and the nominal
        # geometry at share=0. The four observation-supervised physical parameters
        # are preserved above this geometry branch by the public model.
        fitted=torch.lerp(direct,alternate,share)
        if self.residual_expert:
            if cache is None:
                a,b=geom[:2]
                weights=torch.lerp(a["support_weights"],b["support_weights"],share[:n,0].to(a["support_weights"]))
                mean_share=share[:n].mean().to(a["scale_mm"])
                scale=torch.lerp(a["scale_mm"],b["scale_mm"],mean_share)
                local=self.local.fit(inputs,fitted,{"support_weights":weights,"scale_mm":scale})
            else:
                local=cache["local"]
            u=self.local.query(inputs["query"],inputs["scene"],local)
        else:
            local=None
            u=torch.zeros_like(fitted[n:])
        steps=torch.stack((torch.zeros_like(u),u),1)
        return fitted[n:],steps,{"geometry":geom,"local":local,"pose_count":ng}

    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        out=super().forward(inputs,return_diagnostics,support_cache)
        if return_diagnostics:
            ng=out["diagnostics"].get("risk_groups",len(pose_groups(inputs["support"])))
            shares=self._shares(inputs,inputs["query"],ng,out["total"]).flatten()
            out["diagnostics"]["empirical_bayes_prior_share_per_query"]=shares.detach().tolist()
            out["diagnostics"]["local_residual_enabled"]=self.residual_expert
        return out

