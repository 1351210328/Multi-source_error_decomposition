"""Public query, mask and permutation-invariant support summaries for conditional source residual distributions."""
import math
import torch
from geometry import quat_rot,qlog,relative_wxyz
from physical_model import field
from support_posterior import query_support

def command(rows,scene,ref,names):
    p=ref.new_tensor([r['target_pose']['position_mm'] for r in rows])
    r=float(scene['robot_nominal']['reach_reference_mm'])
    p=(p-ref.new_tensor(scene['coordinate_system']['nominal_base_position_mm']))/max(r,1.)
    q=ref.new_tensor([s['target_pose']['orientation_wxyz'] for s in rows])
    a=torch.deg2rad(ref.new_tensor([s['command_joint_deg'] for s in rows]))
    tok=torch.tensor([names.index(s['load_group']) for s in rows],device=ref.device)
    return p,q,torch.cat((a.sin(),a.cos()),1),tok

def support_summary(inputs,support_parts):
    scene=inputs['scene'];ref=support_parts
    names=sorted(inputs['load_groups']);rs=inputs['support'];n=len(rs)
    p,q,j,t=command(rs,scene,ref,names)
    rr=float(scene['robot_nominal']['reach_reference_mm']);rating=max(float(scene['robot_nominal']['rated_payload_kg']),.001)
    y=ref.new_tensor([s['total_position_error_mm'] for s in rs])
    angle_ok=ref.new_tensor([s.get('actual_orientation_wxyz',{}).get('observed_mask',0)==1 and s['target_pose'].get('orientation_available',True) for s in rs])
    ar=ref.new_tensor([s.get('actual_orientation_wxyz',{}).get('value') or [1.,0,0,0] for s in rs])
    ang=(qlog(relative_wxyz(ar,q))*rr-support_parts[:,:3,3:].sum(1)*(rr*math.pi/180))*angle_ok[:,None]
    z=torch.asinh(torch.cat((y,y-support_parts[:,:3,:3].sum(1),ang),1))
    dt,mt=field(scene['installation_translation_mm'],3,ref)
    qt,mr=field(scene['installation_rotation_wxyz'],4,ref)
    dj,mj=field(scene['joint_offset_deg'],6,ref)
    c,mc=field(scene['joint_compliance_rad_per_nm'],6,ref)
    com_motion=rr*rr*.001*9.81*rating
    physical=torch.cat((dt.asinh(),mt,(qlog(qt)*rr).asinh()*mr[:1],mr[:1],(torch.deg2rad(dj)*rr).asinh(),mj,(c*com_motion).asinh(),mc))
    rms=y.square().sum(1).mean().sqrt()
    stat=ref.new_tensor([math.log(max(rr,1.)/1000),math.log1p(rating)/4,math.log2(n/32)/3,float(angle_ok.mean()),
              len({tuple(s['command_joint_deg']) for s in rs})/n,math.log1p(float(rms))])
    origins=scene['robot_nominal'].get('joint_origins_at_zero_mm')
    if origins:
        o=ref.new_tensor(origins);links=torch.diff(torch.cat((torch.zeros_like(o[:1]),o)),dim=0).norm(dim=1)/rr
    else:links=ref.new_zeros(6)
    load=[];load_free=[]
    for k in names:
        mass,mm=field(inputs['load_groups'][k]['mass_kg'],1,ref)
        com,cm=field(inputs['load_groups'][k]['com_flange_mm'],3,ref)
        load.append(torch.cat((mass/rating,mm,com/100,cm)))
        load_free.append(bool((mm<1).any() or (mass>0).any() and ((cm<1).any() or (mc<1).any())))
    movable=torch.stack(((1.-mt*mr[0]).bool(),(~mj.bool().all()).expand(3),torch.ones(3,dtype=torch.bool,device=ref.device),torch.ones(3,dtype=torch.bool,device=ref.device)))
    return dict(p=p,q=q,j=j,t=t,z=z,names=names,static=torch.cat((stat,physical,links)),load=torch.stack(load),
                load_free=torch.tensor(load_free,device=ref.device),movable=movable,mu=z.mean(0),sd=z.std(0,unbiased=False))

def describe(inputs,parent_cache,cache,base):
    ref=base;rows=inputs['query'];n=len(rows)
    p,q,j,t=command(rows,inputs['scene'],ref,cache['names'])
    a,jo,u,_=query_support(inputs,parent_cache['posterior'],ref.double())
    hint=torch.stack((a[:,:3],jo[:,:3],torch.zeros_like(a[:,:3]),u[:,:3]-base[:,3]),dim=1).to(ref)
    m=cache['movable'].expand(n,-1,-1).clone();m[:,2]=cache['load_free'][t,None]
    same=(t[:,None]==cache['t'][None,:]).to(ref)
    d=torch.cdist(p,cache['p']).square();ori=(1-(q@cache['q'].T).square()).clamp_min(0)
    jq=torch.cdist(j,cache['j']).square()
    w0=same;w1=torch.exp(-d/(2*.35**2)-ori/(2*.55**2));w2=w1*(.15+.85*same);w3=torch.exp(-jq/3)*(.20+.80*same)
    def local(w):return (w@cache['z'])/(w.sum(1,keepdim=True)+.15)
    weights=(w0,w1,w2,w3)
    count=torch.stack([v.sum(1).log1p()/4 for v in weights],1)
    rowsx=torch.cat((j,p,quat_rot(q)[:,:,:2].flatten(1),cache['static'].expand(n,-1),cache['load'][t],
            cache['mu'].expand(n,-1),cache['sd'].expand(n,-1),*[local(v) for v in weights],count,
            base.asinh().flatten(1),hint.asinh().flatten(1),m.to(ref).flatten(1)),1)
    return rowsx,base,hint,m
