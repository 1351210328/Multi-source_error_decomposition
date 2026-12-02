from __future__ import annotations
import copy,csv,json
from pathlib import Path
from joint_optimizer_v532 import load_design,make_mapping
from generation_interface_v532 import load_config,clone_with_outer,attach_covariances,evaluate_ur5,real_loss
HERE=Path(__file__).resolve().parent
seed=load_config(HERE/'generation_parameter_protocol_seed.json')
rows=load_design(); targets=[('priority',2.25,1.75,.24),('fallback',2.0,1.75,.24)]
real={'RMS':2.469,'P50':2.212,'P90':3.458,'P95':3.885}
results=[]
for label,sg,se,pc in targets:
 inner=make_mapping(rows,sg,se,pc,1e-4)
 cfg=clone_with_outer(seed,sg,se)
 by={k:{'sigma_translation_mm':v['sigma_translation_mm'],'sigma_rotation_rad':v['sigma_rotation_rad']} for k,v in inner['mapping'].items()}
 cfg=attach_covariances(cfg,{'sigma_phi_rad':1e-4,'covariance_by_model':by})
 cfg['version']='5.3.2-targeted'; cfg['parameters']['r_size_clip_min']=.8; cfg['parameters']['r_size_clip_max']=1.25; cfg['parameters']['r_gamma']=0.0
 cfg['parameters']['r_covariance_by_model']={k:{'sigma_translation_mm':v['sigma_translation_mm'],'sigma_rotation_rad':v['sigma_rotation_rad'],'A_R_target_mm2':v['A_R_target_mm2'],'D_mm2':v['D_mm2'],'expected_P_R':v['expected_P_R']} for k,v in inner['mapping'].items()}
 cfg['parameters']['r_shared_A0_mm2']=inner['A0_mm2']; cfg['parameters']['r_ratio_cap_design']=pc
 stat,diag=evaluate_ur5(cfg)
 loss=real_loss(stat,real)
 cfg['calibration']['targeted_label']=label; cfg['calibration']['actual_stats_mm']=stat; cfg['calibration']['actual_real_loss']=loss; cfg['calibration']['selected_outer']={'sG':sg,'sE':se,'pc':pc,'A0_mm2':inner['A0_mm2']}; cfg['calibration']['inner_mean_P_R']=inner['mean_P_R']; cfg['calibration']['inner_max_P_R']=inner['max_P_R']
 (HERE/f'generation_parameter_protocol_{label}.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 results.append({'label':label,'sG':sg,'sE':se,'pc':pc,'A0_mm2':inner['A0_mm2'],'actual_RMS_mm':stat['RMS'],'actual_P50_mm':stat['P50'],'actual_P90_mm':stat['P90'],'actual_P95_mm':stat['P95'],'actual_real_loss':loss,'solver_status':diag.get('solver_status'),'expected_mean_P_R':inner['mean_P_R'],'expected_max_P_R':inner['max_P_R']})
(HERE/'targeted_candidate_results.csv').open('w',encoding='utf-8',newline='').write('')
with (HERE/'targeted_candidate_results.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
print(json.dumps(results,ensure_ascii=False,indent=2))

