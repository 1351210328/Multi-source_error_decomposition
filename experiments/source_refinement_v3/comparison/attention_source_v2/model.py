"""Direct conditional Deep Sets baselines for total prediction or additive multi-output regression."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from geometry import chain, quat_rot, qlog, qexp, relative_wxyz
from completion import completion_record

SCENE_KEYS=("installation_translation_mm","installation_rotation_wxyz","joint_offset_deg","joint_compliance_rad_per_nm")
LOAD_KEYS=("mass_kg","com_flange_mm")


def known(field,n,ref):
    m=field.get("observed_mask",0)
    bits=m if isinstance(m,list) else [m]*n
    v=field.get("value"); vals=v if isinstance(v,list) else [v]*n
    return ref.new_tensor([float(x) if b else 0. for x,b in zip(vals,bits)]),ref.new_tensor(bits)


def mlp(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,o))


class SceneModel(nn.Module):
    def __init__(self,width=96,total_only=False):
        super().__init__();self.total_only=total_only
        self.cross_key=nn.Linear(width,width,bias=False)
        self.cross_query=nn.Linear(107,width,bias=False)
        self.cross_value=nn.Linear(width,width,bias=False)
        self.cross_out=nn.Linear(width,width,bias=False)
        nn.init.zeros_(self.cross_out.weight)
        self.obs=mlp(107+21,width,width)
        self.query=mlp(107+2*width+1,width,6 if total_only else 24)
        if not total_only:
            self.scene_head=mlp(width+38,width,18)
            self.load_head=mlp(2*width+8,width,4)

    def forward(self,inputs):
        scene=inputs["scene"];sup=inputs["support"];rows=sup+inputs["query"];n=len(sup)
        ref=next(self.parameters());new=ref.new_tensor
        nominal=scene["robot_nominal"];reach=max(nominal["reach_reference_mm"],1.)
        rating=max(nominal["rated_payload_kg"],.001);unit_c=1/(reach*reach/1000*rating*9.81)
        q=torch.deg2rad(new([r["command_joint_deg"] for r in rows]))
        p=new([r["target_pose"]["position_mm"] for r in rows])/1000
        quat=new([r["target_pose"]["orientation_wxyz"] for r in rows]);rot=quat_rot(quat)
        axes,origins,p0,has_geom,_=chain(q,p,scene)
        coord=scene["coordinate_system"]
        is_base=coord["output_frame"] in ("base","robot_base","robot_base_frame","actual_base")
        geom=torch.cat((axes.flatten(1),((origins-p0)*1000/reach).flatten(1)),1)
        # Nominal shape encoded by screw axes and lever origins. Local scope labels only express membership.
        model_feats=torch.cat((torch.sin(q),torch.cos(q),((p-p0)*1000/reach),rot[:,:,:2].flatten(1),
                              geom,new([math.log(reach/1000),math.log1p(rating)/4.,float(is_base),float(has_geom)]).expand(len(rows),4)),1)
        sv=[];sm=[]
        for k,l,scale in zip(SCENE_KEYS,(3,4,6,6),(1.,1.,reach*math.pi/180.,1/unit_c)):
            v,m=known(scene[k],l,ref);sv.append(v*scale);sm.append(m)
        context=torch.cat(sv+sm)
        groups={}
        for key,record in inputs["load_groups"].items():
            mass,mm=known(record["mass_kg"],1,ref);com,cm=known(record["com_flange_mm"],3,ref)
            groups[key]=torch.cat((mass/rating,com/100,mm,cm))
        tokens=[r["load_group"] for r in rows]
        row_load=torch.stack([groups[k] for k in tokens])
        x=torch.cat((model_feats,context.expand(len(rows),-1),row_load),1)
        evidence=[]
        for j,r in enumerate(sup):
            y=new(r["total_position_error_mm"]);a=r["actual_orientation_wxyz"]
            am=float(a["observed_mask"]);aq=new(a["value"] if am else [1,0,0,0])
            yp=qlog(relative_wxyz(aq,quat[j]))*reach*am
            fb,fm=known(r["joint_feedback_deg"],6,ref)
            v,vm=known(r.get("measurement_precision_mm",{}),1,ref)
            evidence.append(torch.cat((y,yp,new([am]),(fb-new(r["command_joint_deg"]))*fm,fm,v,vm)))
        h=self.obs(torch.cat((x[:n],torch.stack(evidence)),1)) if n else ref.new_zeros((0,self.obs[-1].out_features))
        shared=h.mean(0) if n else ref.new_zeros(self.obs[-1].out_features)
        local={}
        for g in groups:
            ids=[j for j,k in enumerate(tokens[:n]) if k==g]
            local[g]=h[ids].mean(0) if ids else torch.zeros_like(shared)
        nq=len(rows)-n
        cross_context=shared.expand(nq,-1)
        if n:
            logits=(self.cross_query(x[n:]) @ self.cross_key(h).T)/math.sqrt(h.shape[1])
            cross_context=cross_context+self.cross_out(logits.softmax(dim=1) @ self.cross_value(h))
        conditioned=torch.cat((x[n:],cross_context,torch.stack([local[k] for k in tokens[n:]]),
                               new([math.log1p(n)]).expand(nq,1)),1)
        raw=self.query(conditioned).reshape(nq,-1,6)
        raw=torch.cat((raw[:,:,:3],torch.rad2deg(raw[:,:,3:]/reach)),dim=2)
        if self.total_only:return {"total":raw[:,0]}
        sc=self.scene_head(torch.cat((shared,context)))
        sc_values=(sc[:3],qexp(sc[3:6]/reach),torch.rad2deg(sc[6:12]/reach),F.softplus(sc[12:])*unit_c)
        records={k:completion_record(scene[k],v,[bool(n)]*v.numel()) for k,v in zip(SCENE_KEYS,sc_values)}
        loads={}
        for g,fields in inputs["load_groups"].items():
            raw_load=self.load_head(torch.cat((shared,local[g],groups[g])))
            v=(rating*torch.sigmoid(raw_load[:1]),raw_load[1:]*50)
            observed_in_group=g in tokens[:n]
            loads[g]={k:completion_record(fields[k],u,[observed_in_group]*u.numel(),scalar=(k=="mass_kg"))
                      for k,u in zip(LOAD_KEYS,v)}
        return {"total":raw.sum(1),"parts":raw,"completion":{"scene":records,"load_groups":loads}}
