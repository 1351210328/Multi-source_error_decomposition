"""Certified rebase estimator followed by an observable-evidence source refinement."""
from base_rebase import SceneModel as FrozenRebase
from allocation import SourceAllocation, encode_refinement


class SceneModel(FrozenRebase):
    def __init__(self,*args,allocation_width=32,allocation_contrast=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.allocation=SourceAllocation(allocation_width,use_contrast=allocation_contrast)

    def base_prediction(self,inputs,return_diagnostics=False,support_cache=None):
        return super().forward(inputs,return_diagnostics,support_cache)

    @staticmethod
    def encode_refinement(inputs,base_parts):
        return encode_refinement(inputs,base_parts)

    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        out=self.base_prediction(inputs,return_diagnostics,support_cache)
        parts=out["parts"]
        features,movable,vectors=encode_refinement(inputs,parts)
        out["parts"]=self.allocation.apply_cached(parts,features,movable,vectors)
        return out
