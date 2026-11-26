"""Scene-balanced total, component and masked completion supervision."""
import math
import torch
from torch.nn import functional as F

SOURCES=("installation","joint","payload","unknown")

def parts_delta(task, pred):
    rows = task["targets"]["query"]
    ref = pred["total"]
    parts = ref.new_tensor([[r["contributions"][k]["position_mean_mm"]+r["contributions"][k]["orientation_rotvec_deg"] for k in SOURCES] for r in rows])
    total = ref.new_tensor([r["total_position_mean_mm"]+r["total_orientation_rotvec_deg"] for r in rows])
    return pred["parts"]-parts, pred["total"]-total

def masked_completion(task, pred):
    nominal = task["inputs"]["scene"]["robot_nominal"]
    radius = nominal["reach_reference_mm"]
    rating = nominal["rated_payload_kg"]
    factor = {"installation_translation_mm":1., "joint_offset_deg":radius*math.pi/180,
              "joint_compliance_rad_per_nm":radius*(radius/1000)*rating*9.81,
              "mass_kg":1/max(rating*.5,1e-6), "com_flange_mm":.02}
    target = task["targets"]["completion"]
    estimate = pred["completion"]
    pairs = [(target["scene"], estimate["scene"])]
    pairs.extend((t,estimate["load_groups"][g]) for g,t in target["load_groups"].items())
    terms = []
    for expected,predicted in pairs:
        for key, entry in expected.items():
            value = predicted[key]["estimate"].reshape(-1)
            truth = value.new_tensor(entry["value"]).reshape(-1)
            mask = value.new_tensor(entry["loss_mask"]).bool().expand_as(value)
            if not mask.any(): continue
            if key=="installation_rotation_wxyz":
                # Projective quaternion chord, first-order equal to angle in radians.
                chord = torch.minimum((value-truth).norm(),(value+truth).norm())
                delta = (2*radius*chord).reshape(1)
            else:
                delta = (value-truth)[mask]*factor[key]
            terms.append(F.smooth_l1_loss(delta, torch.zeros_like(delta)))
    return torch.stack(terms).mean() if terms else pred["total"].sum()*0

def objective(task,pred,part_coeff=2.,completion_coeff=.1):
    part, total = parts_delta(task,pred)
    radius = task["inputs"]["scene"]["robot_nominal"]["reach_reference_mm"]
    scale = total.new_tensor([1.]*3+[radius*math.pi/180]*3)
    def loss(v):
        scaled=v*scale
        return F.smooth_l1_loss(scaled, torch.zeros_like(scaled))
    return loss(total)+part_coeff*loss(part)+completion_coeff*masked_completion(task,pred)


def total_objective(task, pred):
    predicted = pred["total"]
    rows = task["targets"]["query"]
    label = predicted.new_tensor([r["total_position_mean_mm"]+r["total_orientation_rotvec_deg"] for r in rows])
    reach = task["inputs"]["scene"]["robot_nominal"]["reach_reference_mm"]
    scale = predicted.new_tensor([1.]*3 + [math.pi*reach/180.]*3)
    return F.smooth_l1_loss((predicted-label)*scale, torch.zeros_like(label))
