"""Post-lock transfer to new synthetic geometries and a different unknown response field."""
from pathlib import Path
import numpy as np
import torch,sys,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(HERE.parent/'evaluation'),str(ROOT/'experiments/world_sources_v4/evaluation')]
import test_frozen as manifests
from new_geometry_generator import installation,Arm,block
from experiments.source_identification_v6.sentinel_field.universal import generic_gate as field
def main():
    manifests.initialize(json.loads((HERE.parent/'evaluation/lock.json').read_bytes()))
    score=np.zeros((6,2,5));count=0;rng=np.random.default_rng(2835066)
    for g in range(8):
        arm=Arm(rng)
        for inst in range(2):
            pub,s,y,t=installation(arm,rng);count+=len(t)
            pub['scene']['coordinate_system']['scene_frame']['datum']='workstation'  # Fixed synthetic workcell datum.
            for k,m in enumerate([0.,.21,.48]):pub['load_groups'][str(k)]['mass_kg']=block(m*arm.rating)
            for i,b in enumerate(manifests.SIZES):
                task=dict(pub,support=s[:b])
                with torch.inference_mode():ref=manifests.new(task)
                orig=ref['parts'].double().numpy();total=ref['total'].double().numpy()
                # The continuous prior never receives a geometry identity token.
                nominal=dict(task['scene']['robot_nominal']);nominal.pop('robot_model')
                anonymous=dict(task,scene=dict(task['scene'],robot_nominal=nominal))
                active,u=field.proposal(anonymous,field.support_context(anonymous))
                assert np.all(active)
                tail,parts=field.replace_position(total,orig,active,u)
                for j,(pred,components) in enumerate(((total,orig),(tail,parts))):
                    e=pred[:,:3]-t[:,:3];ok=np.abs(components[:,:,:3]-y[:,:,:3])<=manifests.limit[:3]
                    score[i,j]+=np.array([np.linalg.norm(e,axis=1).sum(),np.square(e).sum(),ok.all(1).sum()/3,ok.all((1,2)).sum(),ok[:,3].sum()/3])
    score/=count;score[:,:,1]=np.sqrt(score[:,:,1])
    result=dict(geometries=8,installations=16,seed=2835066,queries_per_budget=count,methods=['frozen v6','v6 plus continuous-field estimate'],fields=['mean_total_length_mm','total_vector_RMSE_mm','four_sources_same_position_axis','all_twelve_position','unknown_single_axis'],budget_table=score.tolist(),six_budget_avg=score.mean(0).tolist(),scope='New anonymous perturbed chains with alternative trigonometric position/mass field and nonzero unknown orientation; known full mechanical and mass inputs, no tuning.')
    (HERE/'geometry_field.json').write_text(json.dumps(result,indent=2));print(result['six_budget_avg'])
if __name__=='__main__':main()

