"""Public-data posterior for rigid installation, joint Jacobian effects and a smooth pose/load field."""
import math
import torch
import torch.nn.functional as F
from geometry import chain, skew, qlog, relative_wxyz

def observed_fraction(field):
    m=field['observed_mask']
    return sum(m)/len(m) if isinstance(m,list) else float(m)

def mechanics(scene,rows,ref):
    n=len(rows)
    r=max(float(scene['robot_nominal']['reach_reference_mm']),1.)
    q=ref.new_tensor([s['command_joint_deg'] for s in rows])
    p=ref.new_tensor([s['target_pose']['position_mm'] for s in rows])
    quat=F.normalize(ref.new_tensor([s['target_pose']['orientation_wxyz'] for s in rows]),dim=1)
    axes,origins,base,available,_=chain(torch.deg2rad(q),p*.001,scene)
    pos=(p-1000*base)/r
    eye=torch.eye(3,device=ref.device,dtype=ref.dtype).expand(n,3,3);zero=torch.zeros_like(eye)
    Hpos=torch.cat((eye,-skew(pos),torch.cross(axes,p[:,None]*.001-origins,dim=-1).transpose(1,2)*1000/r),dim=2)
    Hori=torch.cat((zero,eye,axes.transpose(1,2)),dim=2)
    ki=1-min(observed_fraction(scene['installation_translation_mm']),observed_fraction(scene['installation_rotation_wxyz']))
    kj=1-observed_fraction(scene['joint_offset_deg'])
    scale=ref.new_tensor([ki]*6+[kj]*6)
    return Hpos*scale,Hori*scale,pos,quat

def kernel(a,b,qa,qb,ta,tb):
    # Euclidean distance in units of nominal reach and squared Frobenius rotation discrepancy.
    d=torch.cdist(a,b).square()
    ori=(1.-(qa@qb.T).square()).clamp_min(0)
    local=torch.exp(-.5*d/.35**2-.5*ori/.6**2)
    same=(ta[:,None]==tb[None,:]).to(local)
    return .62*local*(.87+.13*same)+.15+.15*same

def solve_support(inputs,bknown,ref):
    scene=inputs['scene'];rows=inputs['support'];r=max(float(scene['robot_nominal']['reach_reference_mm']),1.)
    H,J,p,q=mechanics(scene,rows,ref)
    names={v:i for i,v in enumerate(sorted(inputs['load_groups']))}
    tok=torch.tensor([names[t['load_group']] for t in rows],device=ref.device)
    # Simulation labels are never consumed by this conditioning operation.
    obs=ref.new_tensor([t['total_position_error_mm'] for t in rows])-bknown[:,:3]
    k=kernel(p,p,q,q,tok,tok)+.10*torch.eye(len(rows),dtype=ref.dtype,device=ref.device)
    L=torch.linalg.cholesky(k);hw=torch.linalg.solve_triangular(L,H.flatten(1),upper=False).reshape_as(H)
    ow=torch.linalg.solve_triangular(L,obs,upper=False)
    A=hw.reshape(-1,12);v=ow.reshape(-1)
    valid=[j for j,t in enumerate(rows) if observed_fraction(t.get('actual_orientation_wxyz',{'observed_mask':0})) and t['target_pose'].get('orientation_available',True)]
    if valid:
        actual=ref.new_tensor([rows[j]['actual_orientation_wxyz']['value'] for j in valid])
        ori=qlog(relative_wxyz(actual,q[valid]))*r-bknown[valid,3:]*(r*math.pi/180.)
        A=torch.cat((A,J[valid].reshape(-1,12)*1.6));v=torch.cat((v,ori.reshape(-1)*1.6))
    prior=ref.new_tensor([2.5]*3+[1.5]*3+[1.5]*6)
    coeff=torch.linalg.solve(A.T@A+torch.diag(prior),A.T@v)
    rem=obs-(H@coeff)
    dual=torch.cholesky_solve(rem,L)
    return dict(p=p,q=q,token=tok,names=names,coeff=coeff,dual=dual,orientation_fraction=len(valid)/len(rows),
                observed_rms=float(torch.sqrt(torch.square(obs).sum(1).mean())),reach=r)

def query_support(inputs,cache,ref):
    rows=inputs['query'];H,J,p,q=mechanics(inputs['scene'],rows,ref)
    co=cache['coeff'];scale=180./(math.pi*cache['reach'])
    a=torch.cat((H[:,:,:6]@co[:6],(J[:,:,:6]@co[:6])*scale),dim=1)
    j=torch.cat((H[:,:,6:]@co[6:],(J[:,:,6:]@co[6:])*scale),dim=1)
    tok=torch.tensor([cache['names'][t['load_group']] for t in rows],device=ref.device)
    k=kernel(p,cache['p'],q,cache['q'],tok,cache['token'])
    u=k@cache['dual']
    return a,j,torch.cat((u,torch.zeros_like(u)),dim=1),k.max(1).values
