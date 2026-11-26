"""One-step constrained generalized least squares around public-input physical parameter estimates."""
import math
import torch
from geometry import chain,skew,qlog,relative_wxyz,quat_rot
from tangent import incremental_mechanisms
from physical_model import field
from support_posterior import kernel

def make_rows(inputs,rows,ref,names):
    scene=inputs['scene'];nom=scene['robot_nominal'];r=float(nom['reach_reference_mm']);rating=max(float(nom['rated_payload_kg']),.001)
    cs=scene['coordinate_system'];q=torch.deg2rad(ref.new_tensor([x['command_joint_deg'] for x in rows]))
    p=ref.new_tensor([x['target_pose']['position_mm'] for x in rows])*.001
    quat=ref.new_tensor([x['target_pose']['orientation_wxyz'] for x in rows]);rot=quat_rot(quat)
    fl=[x.get('nominal_flange_pose',x['target_pose']) for x in rows];fp=ref.new_tensor([x['position_mm'] for x in fl])*.001;fr=quat_rot(ref.new_tensor([x['orientation_wxyz'] for x in fl]))
    a,o,b,has,_=chain(q,p,scene);g=ref.new_tensor(cs.get('scene_frame',{}).get('gravity_m_s2',[0,0,-9.81]))
    tok=torch.tensor([names.index(x['load_group']) for x in rows],device=ref.device)
    return dict(q=q,p=p,quat=quat,rot=rot,flange=fp,fr=fr,axes=a,origins=o,base=b,gravity=g,reach=r,rating=rating,tok=tok,geometry=has)

def initial(inputs,completion,ref):
    s=inputs['scene'];scene=completion['scene'];r=float(s['robot_nominal']['reach_reference_mm']);rt=max(float(s['robot_nominal']['rated_payload_kg']),.001);uc=1/(r**2*.001*rt*9.81)
    keys=('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm')
    widths=(3,4,6,6);v=[];ms=[]
    for key,n in zip(keys,widths):
        x,m=field(s[key],n,ref);prior=scene[key]['estimate'].detach().to(ref).reshape(n)
        v.append(torch.where(m.bool(),x,prior));ms.append(m)
    names=sorted(inputs['load_groups']);com=[];mass=[];mm=[]
    for k in names:
        l=inputs['load_groups'][k];g=completion['load_groups'][k]
        x,m=field(l['mass_kg'],1,ref);mass.append(torch.where(m.bool(),x,g['mass_kg']['estimate'].to(ref).reshape(1))/rt);mm.append(m)
        c,cm=field(l['com_flange_mm'],3,ref);com.append(torch.where(cm.bool(),c,g['com_flange_mm']['estimate'].to(ref).reshape(3))*.001)
    theta=torch.cat([v[0],qlog(v[1])*r,torch.deg2rad(v[2])*r,v[3]/uc,*mass])
    known=torch.cat([ms[0],ms[1][:3],ms[2],ms[3],*mm]).bool()
    return dict(theta=theta,known=known,uc=uc,com=torch.stack(com),names=names)

def exact(rows,info,z):
    r=rows['reach'];tok=rows['tok']
    parts=incremental_mechanisms(rows['q'],rows['p'],rows['rot'],rows['axes'],rows['origins'],rows['base'],
        z[:18],z[12:18]*info['uc'],z[18:][tok]*rows['rating'],info['com'][tok],rows['gravity'],r,False,rows['flange'],rows['fr'])
    return parts

def jacobian(rows,info,z):
    p=rows['p'];o=rows['origins'];a=rows['axes'];b=rows['base'];r=rows['reach'];tok=rows['tok'];g=rows['gravity']
    eye=torch.eye(3,device=p.device,dtype=p.dtype).expand(len(p),-1,-1);zeros=torch.zeros_like(eye)
    B=torch.cat([torch.cat([eye,-skew((p-b)*1000/r)],2),torch.cat([zeros,eye],2)],1)
    J=torch.cat([torch.cross(a,p[:,None]-o,dim=-1).transpose(1,2)*1000/r,a.transpose(1,2)],1)
    fcom=rows['flange']+(rows['fr']@info['com'][tok,:,None]).squeeze(-1)
    tau_unit=(torch.cross(a,fcom[:,None]-o,dim=-1)*g).sum(-1)*rows['rating']
    elastic=J*(tau_unit*z[18:][tok,None]*info['uc']*r)[:,None,:]
    dm=(J@((tau_unit*z[12:18]*info['uc']*r)[:,:,None])).squeeze(-1)
    mass=torch.nn.functional.one_hot(tok,num_classes=len(info['names'])).to(p)[:,None,:]*dm[:,:,None]
    return torch.cat((B,J,elastic,mass),2)

def bounded_step(G,h,z,known):
    lb=torch.full_like(z,-torch.inf);lb[12:]=0.;ub=torch.full_like(z,torch.inf);ub[18:]=2.
    fixed=known.clone();step=torch.zeros_like(z)
    for _ in range(len(z)+1):
        free=~fixed
        if not free.any():break
        ix=free.nonzero().flatten();sub=G[ix[:,None],ix]
        step[ix]=torch.linalg.solve(sub,(h-G@torch.where(fixed,step,0.))[ix])
        candidate=z+step
        bad=((candidate<lb)|(candidate>ub))&free
        if not bad.any():break
        step[bad]=candidate.clamp(lb,ub)[bad]-z[bad];fixed|=bad
    return z+step

def fit(inputs,completion,ref):
    rows=inputs['support'];info=initial(inputs,completion,ref);z=info['theta']
    u=make_rows(inputs,rows,ref,info['names']);r=u['reach']
    if not u['geometry'] or info['known'].all():return dict(info=info,first=z,second=z,active=False,angular_support=0)
    pos=ref.new_tensor([x['total_position_error_mm'] for x in rows]);valid=[j for j,x in enumerate(rows) if x.get('actual_orientation_wxyz',{}).get('observed_mask',0)==1 and x['target_pose'].get('orientation_available',True)]
    nominal=exact(u,info,z).sum(1);H=jacobian(u,info,z)
    xyz=(u['p']-u['base'])*(1000/r)
    gram=kernel(xyz,xyz,u['quat'],u['quat'],u['tok'],u['tok'])+.08*torch.eye(len(rows),device=ref.device,dtype=ref.dtype)
    L=torch.linalg.cholesky(gram)
    A=torch.linalg.solve_triangular(L,H[:,:3].reshape(len(rows),-1),upper=False).reshape(-1,len(z))
    y=torch.linalg.solve_triangular(L,pos-nominal[:,:3],upper=False).flatten()
    gp=A.T@A;hp=A.T@y
    if valid:
        measured=ref.new_tensor([rows[j]['actual_orientation_wxyz']['value'] for j in valid])
        observed=qlog(relative_wxyz(measured,u['quat'][valid]))*r
        T=H[valid,3:].reshape(-1,len(z));v=(observed-nominal[valid,3:]).flatten();ga=T.T@T;ha=T.T@v
    else:ga=torch.zeros_like(gp);ha=torch.zeros_like(hp)
    # Dimensionless Gaussian prior in reach-equivalent mm, plus bounded per-group mass/rating.
    # The simulator's measured unknown orientation is much smaller than its unknown position field.
    scale=pos.square().sum(1).mean().sqrt().clamp(.25,30.).item()
    ridge=ref.new_tensor([3.]*3+[1.]*3+[1.]*6+[.6]*6+[max(scale/.18,1.)**2]*len(info['names']))
    variants=[bounded_step(gp+w*w*ga+torch.diag(ridge),hp+w*w*ha,z,info['known']) for w in (4.,40.)]
    return dict(info=info,first=variants[0],second=variants[1],active=True,angular_support=len(valid))

def predict(inputs,cache,ref):
    if not cache['active']:return None
    u=make_rows(inputs,inputs['query'],ref,cache['info']['names'])
    return [exact(u,cache['info'],cache[k])[:,:,:3] for k in ('first','second')]
