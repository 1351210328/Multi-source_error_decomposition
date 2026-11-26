"""Component-level completion conditional on the masked local physical design."""
import torch


def _bits(field, count):
    mask = field['observed_mask']
    return mask if isinstance(mask, list) else [mask] * count


def completion_record(field, estimate, locally_recoverable, scalar=False):
    estimate = estimate.flatten()
    bits = _bits(field, len(estimate))
    flags = locally_recoverable if len(locally_recoverable) == len(estimate) else [all(locally_recoverable)] * len(estimate)
    visible = field['value'] if isinstance(field['value'], list) else [field['value']] * len(estimate)
    observed = estimate.new_tensor([float(v) if m else 0. for m,v in zip(bits,visible)])
    estimate = torch.where(estimate.new_tensor(bits).bool(), observed, estimate)
    statuses = ['observed' if m else 'imputed' if ok else 'unresolved' for m,ok in zip(bits,flags)]
    if all(s == 'unresolved' for s in statuses):
        value = None
    elif 'unresolved' in statuses:
        value = [v if s != 'unresolved' else None for v,s in zip(estimate,statuses)]
    else:
        value = estimate[0] if scalar else estimate
    if not isinstance(field['observed_mask'],list):
        status = statuses[0] if len(set(statuses)) == 1 else statuses
    else:
        status = statuses
    return {'completed_value':value, 'estimate':estimate[0] if scalar else estimate,
            'observed_mask':field['observed_mask'], 'status':status}


@torch.no_grad()
def conditional_resolutions(design, keep, fixed, tokens, fields, loads,
                            joint, axes, flange, rotation, origins, gravity, compliance,
                            reach, rated):
    """Test distinguishability within the local parametric model including hidden loads.

    The unknown field and noise process are fixed in this structural test. Even
    resolved directions can be statistically weak or confounded by model mismatch.
    """
    blocks = [design]
    masks = [fixed.bool()]
    names = list(fields)
    for token in names:
        mass, com = loads[token][0], loads[token][1:] / 1000
        arm = flange[:,None] + (rotation @ com)[:,None] - origins
        tau_per_kg = (torch.cross(axes,arm,dim=-1)*gravity).sum(-1)
        dm = joint @ (tau_per_kg * compliance * reach * rated)[...,None]
        directions = rotation.transpose(-1,-2) * .1
        projected = (torch.cross(axes[:,:,None,:],directions[:,None,:,:],dim=-1)*gravity).sum(-1)
        dc = joint @ (projected * ((compliance * mass * reach)[None,:,None]))
        active = design.new_tensor([t == token for t in tokens]).reshape(-1,1,1)
        blocks.append(active * torch.cat((dm,dc),-1))
        g = fields[token]
        masks.append(fixed.new_tensor(_bits(g['mass_kg'],1)+_bits(g['com_flange_mm'],3)).bool())
    hidden = ~torch.cat(masks)
    X = torch.cat(blocks,-1)[keep.bool()][:,hidden].double()
    unresolved = torch.ones_like(hidden)
    rank = 0
    cond = None
    if X.numel() > 0:
        _,sv,Vh = torch.linalg.svd(X, full_matrices=X.shape[0] < X.shape[1])
        tol = torch.maximum(sv[0]*2e-5,sv.new_tensor(1e-6))
        rank = int((sv > tol).sum().item())
        if rank:
            cond = float((sv[0]/sv[rank-1]).item())
        leverage = Vh[rank:].square().sum(0)
        unresolved[hidden] = leverage > 1e-5
    flags = (~unresolved).tolist()
    per_scene = [flags[:3], flags[3:6], flags[6:12], flags[12:18]]
    per_load = {name:flags[18+4*i:22+4*i] for i,name in enumerate(names)}
    return per_scene,per_load,{'physical_local_rank':rank, 'unknown_parameter_count':int(hidden.sum()),
        'retained_condition_number':cond,'observation_scalars':int(keep.sum()),
        'scope':'masked physical tangent, including load groups; unknown-field function held fixed'}

