"""Algebraic recovery, gauge rank, replicated arrivals, bounds and gradient checks."""
import copy,json
import torch
from paired_load import PairedLoadProjection,bounded_solve

def design(anchor=True,repeats=False):
    groups={k:torch.tensor([.4,0.,0.,50.]) for k in ('a','b','c')}
    masses=dict(a=.1,b=.5,c=.8)
    fields={k:{'mass_kg':{'value':None,'observed_mask':0}} for k in groups}
    if anchor:
        groups['a'][0]=.1;fields['a']['mass_kg']={'value':.1,'observed_mask':1}
    rows=[];responses=[];ys=[]
    for t in range(7):
        v=torch.tensor([.6+.8*t,1.3-.23*t,t**2*.17],dtype=torch.float64)
        for j,(k,m) in enumerate(masses.items()):
            for _ in range(3 if repeats and j==1 else 1):
                rows.append({'command_joint_deg':[t,0,0,0,0,0],'load_group':k})
                responses.append(v);ys.append(v*m+torch.tensor([.08*j,t*.2,-.3*t+.03*j]))
    return rows,fields,groups,torch.stack(responses),torch.stack(ys)
def main():
    net=PairedLoadProjection(mass_precision=.00001,bias_precision=.00001)
    args=design();a,d=net(*args,1.,True)
    assert d['paired_profiled_mass_rank']==2 and d['paired_mass_nullity']==0
    assert max(abs(float(a[k][0])-v) for k,v in zip(('a','b','c'),(.1,.5,.8)))<.0001
    assert a['a'] is args[2]['a']
    b,_=net(*design(repeats=True),1.,True)
    assert all(torch.equal(a[k],b[k]) for k in a)
    unanch,rank=net(*design(False),1.,True)
    assert rank['paired_mass_nullity']==1
    v=args[3].clone().requires_grad_();pred,_=net(args[0],args[1],args[2],v,args[4],1.)
    (pred['c'][0]+pred['b'][0]).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()) and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0
    perm=list(reversed(range(len(args[0]))))
    pp,_=net([args[0][i] for i in perm],args[1],args[2],args[3][perm],args[4][perm],1.)
    assert all(torch.equal(pp[k],a[k]) for k in a)
    H=torch.tensor([[3.,1.4],[1.4,2.]],dtype=torch.float64);g=torch.tensor([5.,-.8],dtype=torch.float64)
    u,active=bounded_solve(H,g,torch.tensor([.2,.4],dtype=torch.float64));assert torch.allclose(u,torch.tensor([1.,0.],dtype=torch.float64)) and (active!=0).all()
    no,off=net(args[0][::3],args[1],args[2],args[3][::3],args[4][::3],1.,True)
    assert no is args[2] and not off['paired_load_active']
    print(json.dumps({'known_mass_exact':True,'matched_mass_kg':{k:float(v[0].detach()) for k,v in a.items()},'anchored_profiled_rank':d['paired_profiled_mass_rank'],'unanchored_nullity':rank['paired_mass_nullity'],'repeat_invariance':True,'support_permutation':True,'gradient':float(v.grad.norm()),'box_kkt':True,'no_pair_exact':True}))
if __name__=='__main__':main()
