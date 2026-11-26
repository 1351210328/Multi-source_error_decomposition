"""Counterfactual payload refit gated only on publicly supplied installation and load masks."""
import torch
from base_mechanics_v6 import SceneModel as Physical
from incumbent_v5 import SceneModel as Incumbent

def qualifies(inputs):
    def flags(field):
        mask=field['observed_mask'];return mask if isinstance(mask,list) else [mask]
    keys=('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm')
    return all(all(flags(inputs['scene'][k])) for k in keys) and all(not any(flags(g['mass_kg'])) for g in inputs['load_groups'].values())

class SceneModel(Physical):
    def condition(self,inputs):
        if qualifies(inputs):return super().condition(inputs)
        return Incumbent.condition(self,inputs)
    def forward(self,inputs,return_diagnostics=False,support_cache=None):
        if qualifies(inputs):return super().forward(inputs,return_diagnostics,support_cache)
        return Incumbent.forward(self,inputs,return_diagnostics,support_cache)
