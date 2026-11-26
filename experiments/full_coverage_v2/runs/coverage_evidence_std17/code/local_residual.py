"""A support-conditioned posterior for smooth structure left by robust connection geometry."""
import math
import torch
from torch import nn
from direct_geometry import rotation_wxyz
from support_dispersion import support_variance


class LocalResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_length = nn.Parameter(torch.tensor([0.15, -0.35, 0.15]))
        self.log_ridge = nn.Parameter(torch.tensor(-1.6))

    def coordinates(self, rows, scene):
        new = self.log_length.new_tensor
        if not rows:
            return self.log_length.new_empty((0,25))
        q = torch.deg2rad(new([r["command_joint_deg"] for r in rows]))
        p = new([r["target_pose"]["position_mm"] for r in rows])
        origin = new(scene["coordinate_system"]["nominal_base_position_mm"])
        reach = max(float(scene["robot_nominal"].get("reach_reference_mm",1000.0)),1.)
        quat = new([r["target_pose"]["orientation_wxyz"] for r in rows])
        valid = new([r["target_pose"].get("orientation_available",True) for r in rows])[:,None]
        rotation = rotation_wxyz(quat).flatten(1)*valid
        length = self.log_length.clamp(-2,2).exp()
        return torch.cat((torch.cat((q.sin(),q.cos()),1)/(math.sqrt(6)*length[0]),
                          (p-origin)/(reach*length[1]),
                          rotation/(math.sqrt(3)*length[2]),valid),1)

    @staticmethod
    def kernel(x,z):
        return torch.exp(-.5*(x[:,None,:]-z[None,:,:]).square().sum(-1))

    def fit(self, inputs, direct_values, direct_state):
        records = inputs["support"]
        x = self.coordinates(records,inputs["scene"])
        observed = x.new_tensor([r["total_position_error_mm"] for r in records])
        residual = observed-direct_values[:len(records)]
        robust_weight = direct_state["support_weights"].to(x)
        scale = direct_state["scale_mm"].to(x).clamp_min(.015)
        instrument = []
        for r in records:
            field=r.get("measurement_precision_mm",{})
            value=field.get("value")
            if isinstance(value,list):
                value=value[0] if len(value)==1 else None
            instrument.append(float(value) if field.get("observed_mask") in (1,[1]) and value is not None else 0.)
        extra,meta=support_variance(records,x)
        variance=x.new_tensor(instrument).square()
        if meta["active"]:
            variance=variance+extra
        ridge=self.log_ridge.clamp(-6,3).exp()
        diagonal=ridge/robust_weight.clamp_min(.03)+variance/scale.square()+1e-5
        kernel=self.kernel(x,x)
        alpha=torch.linalg.solve(kernel.double()+torch.diag(diagonal.double()),residual.double()).to(x)
        return x,alpha

    def query(self, rows, scene, state):
        x,alpha=state
        return self.kernel(self.coordinates(rows,scene),x)@alpha

