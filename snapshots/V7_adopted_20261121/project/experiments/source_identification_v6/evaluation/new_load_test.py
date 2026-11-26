"""Out-of-training geometry, unknown load masses, observed mechanical parameters."""
import numpy as np
import torch,sys,json
import test_frozen as ev
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ev.ROOT/'experiments/world_sources_v4/evaluation'))
from new_geometry_generator import installation,Arm,block

def run():
    ev.initialize(json.loads((HERE/'lock.json').read_bytes()))
    rng=np.random.default_rng(8871945)
    result=np.zeros((2,2,6,5));n=0
    for g in range(8):
        arm=Arm(rng)
        for rep in range(2):
            pub,support,y,total=installation(arm,rng);n+=len(y)
            for i,b in enumerate(ev.SIZES):
                for mode in range(2):
                    sup=support[:b] if mode else [dict(s,actual_orientation_wxyz=block()) for s in support[:b]]
                    inputs=dict(pub,support=sup)
                    with torch.inference_mode():a=ev.old(inputs);c=ev.new(inputs)
                    assert torch.equal(a['total'],c['total'])
                    for method,v in enumerate((a,c)):
                        err=v['parts'].double().numpy()[:,:,:3]-y[:,:,:3]
                        hit=np.abs(err)<=ev.limit[:3]
                        result[method,mode,i]+=np.array([hit.all(1).sum()/3,hit.all((1,2)).sum(),hit[:,2,:].sum()/3,np.square(err[:,2,:]).sum(),np.square(err[:,3,:]).sum()])
    result/=n;result[:,:,:,3:]=np.sqrt(result[:,:,:,3:])
    out=dict(seed=8871945,models=8,installations=16,queries_per_budget_mode=n,coords='fixed world',methods=['v5','load_gate'],modes=['position support only','position and orientation support'],budgets=ev.SIZES,metrics=['four_source_same_axis','all_twelve','load_hit','load_rms_mm','unknown_rms_mm'],metrics_per_cell=result.tolist(),mean_hit_rate=result[:,:,:,:3].mean(2).tolist())
    (HERE/'new_load_test.json').write_text(json.dumps(out,indent=2));print(out['mean_hit_rate'])
if __name__=='__main__':run()

