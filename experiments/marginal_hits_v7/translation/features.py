"""Scene-constant conservative correction learned from public support records."""
import numpy as np

TOL = 0.158004
GRID = np.arange(-100,101,dtype=np.float64)*0.06
KEYS = ('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm')

def mask(field,n):
    return np.broadcast_to(np.asarray(field['observed_mask'],bool),(n,))

def eligible(inputs):
    return ~mask(inputs['scene'][KEYS[0]],3)

def quant(x):
    return np.quantile(x,[0,.04,.15,.35,.5,.65,.85,.96,1.])

def features(net,public,cache):
    rows=public['support']
    clean=[{k:r[k] for k in ('command_joint_deg','target_pose','load_group','nominal_flange_pose') if k in r} for r in rows]
    support_output=net(dict(public,query=clean),support_cache=cache)
    s=support_output['parts'][:,:,:3].detach().cpu().double().numpy()
    y=np.asarray([r['total_position_error_mm'] for r in rows],dtype=float)
    u=y-s[:,:3].sum(1)
    robot=public['scene']['robot_nominal']
    reach=float(robot['reach_reference_mm'])
    p=np.asarray([r['target_pose']['position_mm'] for r in rows])/reach
    group=np.asarray([r['load_group'] for r in rows])
    allm=[mask(public['scene'][k],w).mean() for k,w in zip(KEYS,(3,4,6,6))]
    ma=[float(mask(g['mass_kg'],1)[0]) for g in public['load_groups'].values()]
    angle=np.mean([float(mask(r['actual_orientation_wxyz'],1)[0]) if 'actual_orientation_wxyz' in r else 0. for r in rows])
    # Estimate the support-wide residual level after accounting for pose variation.
    pos=p-p.mean(0);reg=np.linalg.solve(pos.T@pos+np.eye(3)*.25,pos.T@(u-u.mean(0)))
    detrend=u-pos@reg
    flags=[np.log1p(len(rows)),np.log1p(reach),np.log1p(robot['rated_payload_kg']),len(set(group)),angle,np.mean(ma),*allm]
    packed=[]
    for k in range(3):
        z=u[:,k];ins=s[:,0,k];gp=s[:,3,k];direction=np.eye(3)[k]
        feat=[*flags,*direction,*p.mean(0),*p.std(0),*y.mean(0),*u.mean(0),*np.abs(u).mean(0),*reg[:,k]]
        for v in (z,gp,z-gp,ins,s[:,1,k],s[:,2,k],y[:,k],detrend[:,k]):
            feat.extend(quant(v));feat.extend([v.mean(),v.std(),np.mean(np.abs(v))])
        # Same-pose and load-group statistics are computed from public tokens.
        means=np.array([z[group==g].mean() for g in sorted(set(group))])
        feat.extend([means.min(),means.max(),means.std()])
        packed.append(feat)
    return np.asarray(packed,np.float32)

def utility(error):
    """Number of individually accurate known-install and unknown predictions at each shift."""
    out=[]
    for axis in range(3):
        v=np.zeros(GRID.size,dtype=np.int64)
        for e in (-error[:,0,axis],error[:,3,axis]):
            a=np.sort(e)
            v+=np.searchsorted(a,GRID+TOL,side='right')-np.searchsorted(a,GRID-TOL,side='left')
        out.append(v)
    return np.stack(out)

