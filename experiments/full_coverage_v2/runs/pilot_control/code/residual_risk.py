"""Support-validated remainder model conditional on all physical trends being supplied."""
import math
import torch
from support_dispersion import support_variance
from support_layout import pose_groups, as_query


def observed(field):
    flags=field['observed_mask']
    return all(flags) if isinstance(flags,list) else bool(flags)


def eligible_rows(inputs):
    scene=inputs['scene']
    names=('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm')
    if not all(observed(scene[k]) for k in names):
        return None
    loads={k:all(observed(v[n]) for n in ('mass_kg','com_flange_mm')) for k,v in inputs['load_groups'].items()}
    if not all(loads[r['load_group']] for r in inputs['support']):
        return None
    return [loads[r['load_group']] for r in inputs['support']+inputs['query']]


def smooth(K, y, training, predict, diagonal):
    ss=K[training][:,training]
    sq=K[predict][:,training]
    alpha=torch.linalg.solve(ss.double()+torch.diag(diagonal[training].double()),y[training].double())
    return (sq.double()@alpha).to(y)


def position_remainder(net,inputs,physical,old,metrology,p,q,quat,mass,load_tokens,mode):
    active=eligible_rows(inputs)
    if active is None or not any(active[len(inputs['support']):]) or mode=='old':
        return None,{}
    n=len(inputs['support'])
    if mode=='disable_mix':return old,{}
    if mode=='metrology':return metrology,{}
    if mode not in ('isotropic','risk'):raise ValueError('Unknown residual mode')
    # Periodic joint, spatial, and quaternion projector distances are invariant to
    # a rigid coordinate change of the nominal reference. A scalar Gram matrix
    # acts identically on each output coordinate, including an output rotation.
    qdist=2*torch.sin(.5*(q[:,None]-q[None,:n])).square().sum(-1)
    K=net.pose_payload_kernel(p,quat,mass,load_tokens,inputs['load_groups'],n,torch.exp(-qdist))
    K=K.double()
    target=physical.new_tensor([r['total_position_error_mm'] for r in inputs['support']])
    y=target-physical[:n]
    supplied=physical.new_tensor([r.get('measurement_precision_mm',{}).get('value') or 0 for r in inputs['support']])
    shared_noise=torch.nn.functional.softplus(net.log_noise)+.001
    diagonal=shared_noise.square().expand(n)+supplied.square()+2e-5
    acquisition_variance,metadata=support_variance(inputs['support'],physical)
    if metadata['active']:
        diagonal=diagonal+acquisition_variance
    predictions=smooth(K,y,list(range(n)),list(range(len(K))),diagonal)
    diagnostics={}
    if mode=='risk':
        groups=pose_groups(inputs['support'])
        # Shared known trends permit a genuine held-out risk without estimating
        # any mechanical parameters on observations from the held-out fold.
        if len(groups)>=3:
            with torch.no_grad():
                errors=[]
                for fold in range(3):
                    test_groups=groups[fold::3]
                    held=[i for g in test_groups for i in g]
                    heldset=set(held)
                    train=[i for i in range(n) if i not in heldset]
                    z=smooth(K,y,train,held,diagonal)
                    split=dict(inputs,support=[inputs['support'][i] for i in train],query=[as_query(inputs['support'][i]) for i in held])
                    w=net.robust_head(split,support_mean_mm=physical[train])['residual_mm'][len(train):]
                    # A Euclidean norm gives the same score under output rotation.
                    err=torch.stack(((z-y[held]).norm(dim=-1),(w-y[held]).norm(dim=-1)),dim=1)
                    off=0
                    for group in test_groups:
                        errors.append(err[off:off+len(group)].mean(0))
                        off+=len(group)
                risks=torch.stack(errors).mean(0)
                weight=torch.sigmoid(math.sqrt(len(groups))*torch.log((risks[0]+.001)/(risks[1]+.001)))
            predictions=torch.lerp(predictions,metrology,weight)
            diagnostics={'smooth_group_risk_mm':float(risks[0]),'metrology_group_risk_mm':float(risks[1]),'metrology_weight':float(weight)}
    return predictions,diagnostics

