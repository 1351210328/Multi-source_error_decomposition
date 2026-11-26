"""Public pose/load-conditioned empirical tolerance modes and physically masked source corrections."""
import numpy as np
from scipy.spatial.transform import Rotation as R
KERNEL_BANDWIDTH_MM=0.1580035493562464
D=6
G=1536

def flags(f,n):
    m=np.asarray(f['observed_mask'],dtype=bool).reshape(-1)
    return np.broadcast_to(m,(n,)) if len(m)==1 else m
def vals(f,n):
    m=flags(f,n);v=f['value']
    if v is None:return np.zeros(n)
    v=np.asarray(v if isinstance(v,list) else [v],dtype=object).ravel()
    return np.asarray([float(x) if ok and x is not None else 0. for x,ok in zip(v,m)])
def xyz(rows):return np.asarray([r['target_pose']['position_mm'] for r in rows])
def quat(rows):return np.asarray([r['target_pose']['orientation_wxyz'] for r in rows])
def cond(inputs,pred):
    scene=inputs['scene'];s=inputs['support'];sp=xyz(s);sq=quat(s);labels=[v['load_group'] for v in s]
    y=np.asarray([v['total_position_error_mm'] for v in s]);latent=y-pred[:,:3].sum(1);med=np.median(latent,axis=0)
    t=flags(scene['installation_translation_mm'],3);r=flags(scene['installation_rotation_wxyz'],4).all()
    origin=np.asarray(scene['coordinate_system']['nominal_base_position_mm']);trans=vals(scene['installation_translation_mm'],3)
    dr=(R.from_quat(vals(scene['installation_rotation_wxyz'],4),scalar_first=True).as_matrix()-np.eye(3)) if r else np.zeros((3,3))
    anchor=(sp-origin)@dr.T+trans
    return dict(sp=sp,sq=sq,sg=np.array(labels),latent=latent,median=med,mad=np.median(np.abs(latent-med),axis=0),
          meanI=np.mean(pred[:,0]-anchor,axis=0),reach=max(1.,scene['robot_nominal']['reach_reference_mm']),t=t,r=r,origin=origin,trans=trans,dr=dr,
          j=not flags(scene['joint_offset_deg'],6).any(),cs=flags(scene['joint_compliance_rad_per_nm'],6).all(),ns=len(s),
          orientation=np.mean([bool(flags(v['actual_orientation_wxyz'],4).all()) for v in s])>=.5)

def modes(w,y,current,band):
    # Preceding residuals within 2*band delimit all maximum-mass closed intervals for the empirical measure.
    order=np.argsort(y,kind='stable');y=y[order];v=w[:,order]
    left=np.searchsorted(y,y-2*band,side='left')
    cs=np.column_stack([np.zeros(len(v)),v.cumsum(axis=1)])
    scores=cs[:,1:]-cs[:,left]
    centers=np.clip(current[:,None],(y-band)[None],(y[left]+band)[None])
    win=scores.max(1,keepdims=True)
    j=np.argmin(np.where(scores>=win-1e-12,np.abs(centers-current[:,None]),np.inf),axis=1)
    return centers[np.arange(len(v)),j]

def features(pub,p,c):
    q=pub['query'];pos=xyz(q);ori=quat(q);load=pub['load_groups'];n=len(q)
    qp=(pos[:,None,:]-c['sp'][None])/c['reach'];oriDot=abs(ori@c['sq'].T)
    eq=np.asarray([r['load_group'] for r in q])[:,None]==c['sg'][None]
    logw=-np.square(qp).sum(-1)/(.35**2*2)-(1-np.minimum(1,oriDot)**2)/(.48**2*2)-.9*(~eq)
    w=np.exp(logw-logw.max(axis=1,keepdims=True));w/=w.sum(1,keepdims=True)
    u=p[:,3];mean=w@c['latent'];narrow=np.empty_like(mean);wide=np.empty_like(mean)
    for a in range(3):
        narrow[:,a]=modes(w,c['latent'][:,a],u[:,a],KERNEL_BANDWIDTH_MM)
        wide[:,a]=modes(w,c['latent'][:,a],u[:,a],max(KERNEL_BANDWIDTH_MM,.4*c['mad'][a]))
    mass=np.array([flags(load[r['load_group']]['mass_kg'],1)[0] for r in q]);known=np.array([flags(load[r['load_group']]['com_flange_mm'],3).all() for r in q])
    zero=np.array([vals(load[r['load_group']]['mass_kg'],1)[0]==0 for r in q])&mass
    freeI=p[:,0]-(pos-c['origin'])@c['dr'].T-c['trans']
    tx=(~c['t']).astype(float);ir=np.ones(3) if not c['r'] else tx
    enabled=[np.broadcast_to(ir,(n,3)),float(c['j']),((~zero)&(~(mass&known&c['cs'])))[:,None]]
    dx=np.zeros((n,3,3,D),dtype='f')
    for s,v in enumerate((freeI,p[:,1],p[:,2])):
        v=np.asarray(v,dtype='d');mag=np.linalg.norm(v,axis=1,keepdims=True);unit=v/np.maximum(mag,1e-12)
        if s==0:
            # Apply empirical unknown-centering only as a constant missing installation translation.
            terms=[-v,-np.broadcast_to(c['meanI']*tx,v.shape),np.broadcast_to(c['median']*tx,v.shape),
               np.broadcast_to(np.mean(c['latent'],axis=0)*tx,v.shape),
               np.broadcast_to(np.sign(c['median'])*np.minimum(abs(c['median']),KERNEL_BANDWIDTH_MM)*tx,v.shape),
               -v*min(1,KERNEL_BANDWIDTH_MM/max(np.linalg.norm(c["meanI"]),1e-12))]
        else:
            # Preserve the direction of the uncertain joint/load response vector. Use the unknown residual evidence only along it.
            def projected(z):
                scalar=np.sum((u-z)*unit,axis=1,keepdims=True)
                return np.clip(scalar,-mag,mag)*unit
            terms=[-v,-unit*np.minimum(mag,KERNEL_BANDWIDTH_MM),projected(narrow),projected(wide),projected(mean),
                   -v*np.minimum(1,3*KERNEL_BANDWIDTH_MM/np.maximum(mag,1e-12))]
        dx[:,s]=np.stack(terms,axis=-1)*np.asarray(enabled[s])[...,None] if not isinstance(enabled[s],float) else np.stack(terms,axis=-1)*enabled[s]
    base=(0 if c['ns']<=16 else 1 if c['ns']<=64 else 2)+3*int(c['orientation'])+6*int(c['r'])+12*int(c['j'])+24*int(c['cs'])
    groups=np.zeros((n,3,2),dtype='i2')
    for s,v in enumerate((freeI,p[:,1],p[:,2])):
        # Installation choices depend only on the observed support set; a fixed offset remains constant over queries.
        if s==0:
            value=np.broadcast_to(np.linalg.norm(c['meanI']),(n,));state=np.broadcast_to(np.linalg.norm(c['mad'])>.6,(n,));mb=0
        else:
            value=np.linalg.norm(v,axis=1);state=np.linalg.norm(u,axis=1)>.65;mb=mass.astype(int)
        coarse=base+48*mb
        detailed=coarse*16+np.digitize(value,[.12,.4,1.2])+4*state.astype(int)+8*int(np.linalg.norm(c['mad'])>1.)
        groups[:,s,0]=coarse;groups[:,s,1]=detailed
    return dx,groups

