"""Conditional source decomposition with masked physical parameters and residual kernels.

Input is a single episode's public inputs. Ordering: installation, joint, payload,
unknown. Output coordinates are XYZ (mm) then relative rotation vector (degrees).
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

from geometry import chain, quat_rot, qexp, qlog, relative_wxyz, skew


def field(d, size, ref):
    value = d.get('value')
    numbers = value if isinstance(value, list) else [value]*size
    mask = d.get('observed_mask', 0)
    mask = mask if isinstance(mask,list) else [mask]*size
    numeric = [float(x) if m and isinstance(x,(int,float)) else 0. for x,m in zip(numbers,mask)]
    return ref.new_tensor(numeric),ref.new_tensor(mask)


def mlp(widths):
    layers=[]
    for i,(a,b) in enumerate(zip(widths,widths[1:])):
        if i:
            layers.append(nn.SiLU())
        layers.append(nn.Linear(a,b))
    return nn.Sequential(*layers)


from completion import completion_record, conditional_resolutions
from support_dispersion import support_variance
from robust_connection import RobustConnectionPrior
from pose_kernel import PosePayloadKernel
from residual_risk import eligible_rows, position_remainder
from paired_load import PairedLoadProjection
from source_contrast import SourceContrast, support_strength
from tangent import calibration_tangents, incremental_mechanisms, gravity_tangents


class SceneModel(nn.Module):
    """Single-episode differentiable inference. Never reads targets or audit metadata."""
    def __init__(self, width=48, nonlinear=True, tangent=True, robust=True, residual_mode="risk"):
        super().__init__()
        self.adaptation = SourceContrast()
        self.pose_payload_kernel = PosePayloadKernel()
        self.paired_load = PairedLoadProjection()
        self.paired_enabled = True
        self.robust = robust
        self.robust_head = RobustConnectionPrior()
        self.robust_mix_logit = nn.Parameter(torch.tensor([-4.0, 4.0]))
        self.residual_mode = residual_mode
        self.nonlinear = nonlinear
        self.tangent = tangent
        self.log_gravity_scale = nn.Parameter(torch.tensor(-2.48))
        self.log_tangent_scale = nn.Parameter(torch.tensor(0.0))
        # Pose features: periodic joint angles, relative TCP, orientation axes,
        # nominal scale, nominal payload and two availability flags.
        self.obs = mlp([25+6+3+12+9,width,width])
        self.group = mlp([width*2+9,width,4])
        self.hyper = mlp([width+36+2,width,40])
        self.embedding = mlp([25,width,12])
        self.unknown = mlp([25+width+4,width,6])
        self.log_noise = nn.Parameter(torch.tensor(-3.5))
        self.kernel_logscales = nn.Parameter(torch.tensor([.1,.2,.8,1.0,.0]))
        for head in (self.group,self.hyper,self.unknown):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, inputs, return_diagnostics=False):
        scene=inputs['scene']
        support=inputs['support']
        query=inputs['query']
        rows=support+query
        if not rows or not query:
            raise ValueError('At least one query is required')
        ns=len(support)
        ref=self.log_noise
        new=ref.new_tensor
        nominal=scene['robot_nominal']
        reach=max(float(nominal['reach_reference_mm']),1.)
        rating=max(float(nominal['rated_payload_kg']),.001)
        unit_c=1/(reach*(reach/1000)*rating*9.81)
        frame=scene['coordinate_system']['output_frame']
        base_frame=frame in ('base','robot_base','robot_base_frame','actual_base')
        q=torch.deg2rad(new([r['command_joint_deg'] for r in rows]))
        pos=new([r['target_pose']['position_mm'] for r in rows])/1000
        qtar=new([r['target_pose']['orientation_wxyz'] for r in rows])
        rot=quat_rot(qtar)
        axes,origins,pbase,has_geom,joint_frame=chain(q,pos,scene)
        p=(pos-pbase)*(1000/reach)
        orientok=new([float(r['target_pose'].get('orientation_available',True)) for r in rows])
        rfeatures=rot[:,:,:2].flatten(1)*orientok[:,None]
        sd=new([math.log(reach/1000),math.log1p(rating)/4])
        x=torch.cat((torch.sin(q),torch.cos(q),p,rfeatures,
                     sd.expand(len(rows),2),orientok[:,None],q.new_full((len(rows),1),float(has_geom))),dim=-1)
        # all components of the observation vector have equivalent lever-tip mm units
        y_pos=new([r['total_position_error_mm'] for r in support]).reshape(ns,3)
        actual_masks=new([r.get('actual_orientation_wxyz',{}).get('observed_mask',0) for r in support])
        qa=new([r.get('actual_orientation_wxyz',{}).get('value') or [1,0,0,0] for r in support]).reshape(ns,4)
        y_rot=qlog(relative_wxyz(qa,qtar[:ns]))*reach
        y=torch.cat((y_pos,y_rot*actual_masks[:,None]),1)
        keep=torch.cat((torch.ones_like(y_pos),actual_masks[:,None].expand(ns,3)*orientok[:ns,None]),1)
        acquisition_variance,acquisition_diagnostics=support_variance(support,q)
        fb=[]; quality=[]
        for r in support:
            # Trained support embeddings saw no measured joint feedback.
            # Independent within-condition repeats enter the covariance instead.
            v,m=field({},6,q)
            fb.append(torch.cat(((v-new(r['command_joint_deg']))*m,m)))
            precision,pm=field(r.get('measurement_precision_mm',{}),1,q)
            ri,rm=field(r.get('repeat_index',{}),1,q)
            # The training data supplied no validated per-instrument, quality or batch
            # decay coefficients. Their measured stratum information enters the
            # observation covariance through the explicit availability-aware encoder.
            quality.append(torch.cat((precision.log1p(),pm,new([0.,0.]),ri.log1p(),rm,new([0.,0.,0.]))))
        fb=torch.stack(fb) if ns else q.new_empty(0,12)
        quality=torch.stack(quality) if ns else q.new_empty(0,9)
        obs=self.obs(torch.cat((x[:ns],y,keep[:,3:],fb,quality),1))
        h=obs.mean(0) if ns else q.new_zeros(self.obs[-1].out_features)
        def get(key,size):
            return field(scene[key],size,q)
        dt,mt=get('installation_translation_mm',3)
        quat,mr=get('installation_rotation_wxyz',4)
        delta,md=get('joint_offset_deg',6)
        comp,mc=get('joint_compliance_rad_per_nm',6)
        raw=torch.cat((dt,qlog(quat)*reach,torch.deg2rad(delta)*reach,comp/unit_c))
        fixed=torch.cat((mt,mr[:3],md,mc))
        rho=self.hyper(torch.cat((h,raw*fixed,fixed,sd)))
        theta0=torch.cat((rho[:12],F.softplus(rho[12:18])))
        theta0=torch.where(fixed.bool(),raw,theta0)
        sigma=torch.exp(rho[18:36].clamp(-4,4))*(1-fixed)
        if base_frame:
            sigma=torch.cat((sigma[:6]*0,sigma[6:]))
        group_values={}; row_tokens=[r['load_group'] for r in rows]
        for token, values in inputs['load_groups'].items():
            ids=[i for i,t in enumerate(row_tokens[:ns]) if t==token]
            gh=obs[ids].mean(0) if ids else h*0
            m,mm=field(values['mass_kg'],1,q)
            c,cm=field(values['com_flange_mm'],3,q)
            g=self.group(torch.cat((h,gh,m/rating,c/100,mm,cm,new([math.log1p(len(ids))]))))
            mass=torch.where(mm.bool(),m,.5*rating*torch.sigmoid(g[:1]))
            com=torch.where(cm.bool(),c,g[1:]*50+new([0,0,50]))
            group_values[token]=torch.cat((mass,com))
        load=torch.stack([group_values[t] for t in row_tokens])
        mass=load[:,0]
        com_local=load[:,1:]/1000
        flange_pos=new([r.get('nominal_flange_pose',r['target_pose'])['position_mm'] for r in rows])/1000
        flange_rot=quat_rot(new([r.get('nominal_flange_pose',r['target_pose'])['orientation_wxyz'] for r in rows]))
        com=torch.einsum('nij,nj->ni',flange_rot,com_local)
        # Column j encodes the local physical effect per normalized unknown theta_j.
        lever=pos[:,None]-origins
        jv=torch.cross(axes,lever,dim=-1)*(1000/reach)
        force=new(scene['coordinate_system'].get('scene_frame',{}).get('gravity_m_s2',[0,0,-9.81]))
        declared=scene['coordinate_system'].get('installation_parameter_reference') if base_frame else None
        if declared is not None:
            base0=quat_rot(new(declared['nominal_base_orientation_wxyz']))
            force=base0.T@new(declared.get('scene_frame',{}).get('gravity_m_s2',[0,0,-9.81]))
        torque_per_kg=(torch.cross(axes,flange_pos[:,None]+com[:,None]-origins,dim=-1)*force).sum(-1)
        joint=torch.cat((jv,axes),dim=2).transpose(1,2)
        pair_info={'paired_load_active':False,'paired_pose_count':0}
        if self.paired_enabled and has_geom and ns>=2:
            initial_compliance=theta0[12:18]*unit_c
            per_rated_response=(joint[:ns,:3]@(torque_per_kg[:ns]*initial_compliance*rating*reach)[:,:,None]).squeeze(-1)
            group_values,pair_info=self.paired_load(support,inputs['load_groups'],group_values,
                                                per_rated_response,y_pos,rating,return_diagnostics)
            if pair_info['paired_load_active']:
                load=torch.stack([group_values[t] for t in row_tokens])
                mass=load[:,0]
        tau=torque_per_kg*mass[:,None]
        elastic=joint*(tau*unit_c*reach)[:,None,:]
        I=torch.eye(3,device=q.device).expand(len(q),3,3)
        zero=torch.zeros_like(I)
        B=torch.cat((torch.cat((I,-skew(p)),2),torch.cat((zero,I),2)),1)
        if base_frame: B=B*0
        A=torch.cat((B,joint,elastic),dim=2)
        T=calibration_tangents(pos,rot,origins,joint_frame,reach)
        # Scene generation labels define the geometry of v4, whereas measurement in
        # actual base includes unknown manufacturing and tool-registration effects.
        tangent_scale=F.softplus(self.log_tangent_scale)*(1. if base_frame else .07)
        if self.tangent:
            U=gravity_tangents(joint,axes,origins,joint_frame,force)
            T=torch.cat((T,U*F.softplus(self.log_gravity_scale)),dim=-1)*tangent_scale
        else:
            T=T*0.
        # Covariance is block diagonal in output axes. Parameters are joint across axes.
        f=torch.cat((x,h.expand(len(q),-1),load[:,:1]/rating,load[:,1:]/100),1)
        mean=self.unknown(f)
        emb=self.embedding(x)
        scales=F.softplus(self.kernel_logscales)+.01
        feat=torch.cat((p*scales[0],rfeatures*scales[1],x[:,:12]*scales[2]/2,
                        mass[:,None]/rating*scales[3],emb*scales[4]),1)
        channel_scale=F.softplus(rho[36:38]).repeat_interleave(3)+.005
        covariance_note={'reason':'no_source_specific_observations','informative_pose_count':0}
        if ns:
            d2=(feat[:,None]-feat[None,:ns]).square().sum(-1)
            learned_gram=torch.exp(-.5*d2)
            K=self.pose_payload_kernel(p,qtar,mass/rating,row_tokens,inputs["load_groups"],ns,learned_gram)
            # Sparse observed-output indices avoid fictitious zero orientation observations.
            si,di=keep.bool().nonzero(as_tuple=True)
            H=A[si,di,:]
            HS=H*sigma
            noise=F.softplus(self.log_noise+rho[38].clamp(-3,3))+.001
            supplied=torch.expm1(quality[:,0]).clamp(0,100)
            nvar=noise.square()+supplied[si].square()*quality[si,1]*(di<3)
            if acquisition_diagnostics['active']:
                nvar=nvar+acquisition_variance[si]*(di<3)
            Kobs=K[si[:,None],si[None,:]]*(di[:,None]==di[None,:]).to(q)*channel_scale[di,None].square()
            Ht=T[si,di,:]
            gram=Kobs+HS@HS.T+Ht@Ht.T
            C=gram+torch.diag(nvar+2e-5)
            error=y[si,di]-H@theta0-mean[si,di]
            dual=torch.linalg.solve(C.double(),error.double()).to(q)
            if base_frame and ns>=8:
                # Huber IRLS with one common weight for each position triple; clamp
                # only measurement precision, never the observed positions.
                for _ in range(6):
                    residual=error-gram@dual
                    posres=y.new_zeros((ns,6)).index_put((si,di),residual)
                    size=posres[:,:3].square().mean(1).clamp_min(1e-14).sqrt()
                    threshold=1.5*(size.detach().median()/.889).clamp_min(.001)
                    weight=(threshold/size).clamp(.002,1)
                    C=gram+torch.diag((nvar+2e-5)/weight[si])
                    dual=torch.linalg.solve(C.double(),error.double()).to(q)
            if bool((sigma>0).any().item()):
                anchor,count=support_strength(support,inputs['load_groups'])
                if anchor>0:
                    effective_noise=(nvar+2e-5)/weight[si] if base_frame and ns>=8 else nvar+2e-5
                    unknown_gram=Kobs+Ht@Ht.T
                    variances,covariance_note=self.adaptation(HS,unknown_gram,effective_noise,error,anchor,return_diagnostics)
                    if covariance_note['reason']=='support_conditioned':
                        sqrt=variances.sqrt()
                        sigma=sigma*sqrt[:3].repeat_interleave(6)
                        HS=H*sigma
                        Ht=Ht*sqrt[3]; T=T*sqrt[3]
                        channel_scale=channel_scale*sqrt[3]
                        revised=HS@HS.T+variances[3]*unknown_gram+torch.diag(effective_noise)
                        dual=torch.linalg.solve(revised.double(),error.double()).to(q)
                covariance_note['informative_pose_count']=count
            theta=theta0+sigma*(HS.T@dual)
            add=K[:,si]*dual*channel_scale[di].square()
            corrected=mean+add@F.one_hot(di,6).to(q)+T@(Ht.T@dual)
        else:
            theta=theta0
            corrected=mean
        # Positive compliance, with provided coefficients held exactly.
        cphys=torch.where(mc.bool(),comp,theta[12:18].clamp_min(0)*unit_c)
        pB=B@theta[:6]
        pJ=joint@theta[6:12]
        pL=elastic@(cphys/unit_c)
        physical=torch.stack((pB,pJ,pL),dim=1)
        base_delta=None
        if declared is not None:
            delta_world=quat_rot(qexp(theta[3:6]/reach))
            base_delta=base0.T@delta_world@base0
        if has_geom and self.nonlinear:
            # Evaluate the same counterfactual map on support and query. This
            # supplies the known physical trend used in residual conditioning.
            physical=incremental_mechanisms(q.double(),pos.double(),rot.double(),
                axes.double(),origins.double(),pbase.double(),theta.double(),cphys.double(),
                mass.double(),com_local.double(),force.double(),reach,base_frame,
                flange_pos.double(),flange_rot.double(),None if base_delta is None else base_delta.double()).to(q)
        residual_diagnostics={}
        if self.robust and ns:
            robust=self.robust_head(inputs,support_mean_mm=physical[:ns,:,:3].sum(1))
            mix=torch.sigmoid(self.robust_mix_logit[int(base_frame)])
            xyz=torch.lerp(corrected[:,:3],robust['residual_mm'],mix)
            alternate,residual_diagnostics=position_remainder(self,inputs,physical[:,:,:3].sum(1),
                corrected[:,:3],robust['residual_mm'],p,q,qtar,mass/rating,row_tokens,self.residual_mode)
            if alternate is not None:
                accepted=torch.tensor(eligible_rows(inputs),dtype=torch.bool,device=q.device)[:,None]
                xyz=torch.where(accepted,alternate,xyz)
            corrected=torch.cat((xyz,corrected[:,3:]),dim=1)
        if base_delta is not None:
            # Unknown-field components in these paired virtual views are defined
            # in the workstation frame. The B-U interaction splits equally.
            transfer=.5*(corrected[:,:3]-corrected[:,:3]@base_delta.T)
            shift=torch.cat((transfer,torch.zeros_like(transfer)),dim=1)
            physical=torch.stack((physical[:,0]+shift,physical[:,1],physical[:,2]),dim=1)
            corrected=corrected-shift
        parts=torch.cat((physical[ns:],corrected[ns:,None,:]),dim=1)
        parts=torch.cat((parts[:,:,:3],torch.rad2deg(parts[:,:,3:]/reach)),dim=2)
        # Gauge/ambiguity analysis is reported separately from token-level coverage.
        vals=[theta[:3],qexp(theta[3:6]/reach),torch.rad2deg(theta[6:12]/reach),cphys]
        keys=['installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm']
        scene_ok,group_ok,diagnostics=conditional_resolutions(A[:ns],keep,fixed,
            row_tokens[:ns],inputs['load_groups'],group_values,joint[:ns],axes[:ns],
            flange_pos[:ns],flange_rot[:ns],origins[:ns],force,cphys,reach,rating)
        for token, identifiable in pair_info.get("mass_identifiable", {}).items():
            group_ok[token][0] = group_ok[token][0] and identifiable
        scene_rec={k:completion_record(scene[k],v,ok) for k,v,ok in zip(keys,vals,scene_ok)}
        load_records={}
        for token,fields in inputs['load_groups'].items():
            group=group_values[token]
            load_records[token]={'mass_kg':completion_record(fields['mass_kg'],group[:1],group_ok[token][:1],True),
                                 'com_flange_mm':completion_record(fields['com_flange_mm'],group[1:],group_ok[token][1:])}
        result={'parts':parts,'total':parts.sum(1),
                'completion':{'scene':scene_rec,'load_groups':load_records}}
        if return_diagnostics:
            result['diagnostics']=dict(diagnostics,**residual_diagnostics,**pair_info)
        if return_diagnostics:
            result['diagnostics']['acquisition_evidence']=acquisition_diagnostics
            result['diagnostics']['source_covariance']=covariance_note
        return result
