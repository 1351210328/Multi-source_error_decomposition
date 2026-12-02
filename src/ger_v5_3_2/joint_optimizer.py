from __future__ import annotations
import csv, json, math, copy
from pathlib import Path
import numpy as np
from generation_interface_v532 import load_config, clone_with_outer, attach_covariances, sigma_from_energy, evaluate_ur5, real_loss
HERE=Path(__file__).resolve().parent
V531=HERE.parent/'geu_v5_3_1'; BASE=HERE/'generation_parameter_protocol_seed.json'; TARGET={'RMS':2.469,'P50':2.212,'P90':3.458,'P95':3.885}
def load_design():
 rows=list(csv.DictReader((V531/'expanded_validation_results.csv').open(encoding='utf-8')))
 if len(rows)!=65: raise RuntimeError(f'expected 65 design rows, got {len(rows)}')
 return rows
def find_A0(D,pc,target=.20):
 cap=pc/(1-pc)
 def mean(a0):
  ar=np.minimum(a0,cap*D); return float(np.mean(ar/(D+ar)))
 lo,hi=0.,float(np.max(D)*cap*100.)
 if mean(hi)<target: raise RuntimeError('inner R target infeasible')
 for _ in range(80):
  mid=(lo+hi)/2
  if mean(mid)<target: lo=mid
  else: hi=mid
 return hi,mean(hi)
def make_mapping(rows,sG,sE,pc,sigma_phi):
 G=np.asarray([float(r['G_position_rms_mm']) for r in rows]); E=np.asarray([float(r['E_position_rms_mm']) for r in rows]); L=np.asarray([float(r['chain_length_m']) for r in rows]); D=(sG*G)**2+(sE*E)**2; A0,mean=find_A0(D,pc); ar=np.minimum(A0,pc/(1-pc)*D); mapping={}; ratios=[]
 for i,r in enumerate(rows):
  sigma=sigma_from_energy(float(ar[i]),float(L[i]**2),sigma_phi)
  mapping[r['model']]={'A_G_mm2':float((sG*G[i])**2),'A_E_mm2':float((sE*E[i])**2),'D_mm2':float(D[i]),'A_R_target_mm2':float(ar[i]),'sigma_translation_mm':sigma,'sigma_rotation_rad':float(sigma_phi),'chain_length_m':float(L[i]),'expected_P_R':float(ar[i]/(D[i]+ar[i]))}; ratios.append(mapping[r['model']]['expected_P_R'])
 return {'A0_mm2':float(A0),'pc':float(pc),'mean_P_R':float(np.mean(ratios)),'max_P_R':float(np.max(ratios)),'min_P_R':float(np.min(ratios)),'mapping':mapping}
def proxy(rows,sG,sE,inner):
 ur=next(r for r in rows if r['model']=='UR5'); g=float(ur['G_position_rms_mm'])*sG; e=float(ur['E_position_rms_mm'])*sE; rr=math.sqrt(inner['mapping']['UR5']['A_R_target_mm2']); return math.sqrt(g*g+e*e+rr*rr)
def main():
 rows=load_design(); seed=load_config(BASE); candidates=[]
 for sG in np.linspace(0.75,2.25,7):
  for sE in np.linspace(1.5,2.75,6):
   for pc in (.24,.25):
    try:
     inner=make_mapping(rows,float(sG),float(sE),pc,1e-4); pr=proxy(rows,float(sG),float(sE),inner); candidates.append({'sG':float(sG),'sE':float(sE),'pc':pc,'A0_mm2':inner['A0_mm2'],'proxy_UR5_RMS_mm':pr,'proxy_real_loss':float(np.log(pr/TARGET['RMS'])**2),'mean_P_R':inner['mean_P_R'],'max_P_R':inner['max_P_R'],'status':'PROXY_PASS'})
    except Exception as exc: candidates.append({'sG':float(sG),'sE':float(sE),'pc':pc,'status':'FAIL','error':str(exc)})
 valid=[x for x in candidates if x['status']=='PROXY_PASS' and x['max_P_R']<=.25]; valid.sort(key=lambda x:(x['proxy_real_loss'],abs(x['mean_P_R']-.2)))
 actual=[]
 for cand in valid[:80]:
  cfg=clone_with_outer(seed,cand['sG'],cand['sE']); inner=make_mapping(rows,cand['sG'],cand['sE'],cand['pc'],1e-4); by={k:{'sigma_translation_mm':v['sigma_translation_mm'],'sigma_rotation_rad':v['sigma_rotation_rad']} for k,v in inner['mapping'].items()}; cfg=attach_covariances(cfg,{'sigma_phi_rad':1e-4,'covariance_by_model':by})
  try:
   stat,diag=evaluate_ur5(cfg); cand.update({'actual_RMS_mm':stat['RMS'],'actual_P50_mm':stat['P50'],'actual_P90_mm':stat['P90'],'actual_P95_mm':stat['P95'],'actual_real_loss':real_loss(stat,TARGET),'solver_status':diag.get('solver_status'),'status':'ACTUAL_PASS' if diag.get('solver_status')=='PASS' else 'ACTUAL_FAIL'}); cand['mapping']=inner; actual.append((cand,cfg,inner))
  except Exception as exc: cand.update({'status':'ACTUAL_FAIL','error':type(exc).__name__+': '+str(exc)}); actual.append((cand,None,inner))
 passed=[x for x in actual if x[0].get('status')=='ACTUAL_PASS']
 if not passed: raise RuntimeError('No actual candidate survived')
 chosen,cfg,inner=min(passed,key=lambda x:(x[0]['actual_real_loss'],abs(x[0]['mean_P_R']-.2),x[0]['max_P_R']))
 cfg['version']='5.3.2'; cfg['base_branch']='review/geu-v5.3.1-final-calibration'; cfg['base_commit']='7e08541a0e2d1f2a4bbf374a4edbbe117759f2df'; cfg['calibration'].update({'status':'ACTUAL_CANDIDATE_SELECTED','real_targets_mm':TARGET,'selected_outer':{k:chosen[k] for k in ('sG','sE','pc','A0_mm2')},'actual_stats_mm':{k:chosen['actual_'+k+'_mm'] for k in ('RMS','P50','P90','P95')},'actual_real_loss':chosen['actual_real_loss'],'inner_mean_P_R':inner['mean_P_R'],'inner_max_P_R':inner['max_P_R']})
 p=cfg['parameters']; p.update({'r_translation_reference_mm':float(np.mean([v['sigma_translation_mm'] for v in inner['mapping'].values()])),'r_rotation_rad':1e-4,'r_gamma':0.0,'r_size_clip_min':0.0,'r_size_clip_max':10.0,'r_length':list(cfg['R']['length']),'r_covariance_by_model':{k:{'sigma_translation_mm':v['sigma_translation_mm'],'sigma_rotation_rad':v['sigma_rotation_rad'],'A_R_target_mm2':v['A_R_target_mm2'],'D_mm2':v['D_mm2'],'expected_P_R':v['expected_P_R']} for k,v in inner['mapping'].items()},'outer_scale_sG':chosen['sG'],'outer_scale_sE':chosen['sE'],'r_shared_A0_mm2':inner['A0_mm2'],'r_ratio_cap_design':chosen['pc']})
 cfg['calibration']['protocol_sha256_before_selection']=__import__('hashlib').sha256(BASE.read_bytes()).hexdigest(); (HERE/'generation_parameter_protocol.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 fields=sorted({k for c in candidates for k in c});
 with (HERE/'optimization_candidates.csv').open('w',encoding='utf-8',newline='') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(candidates)
 with (HERE/'actual_candidate_results.csv').open('w',encoding='utf-8',newline='') as f:
  fields=sorted({k for c,_,_ in actual for k in c if k!='mapping'}); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows([{k:v for k,v in c.items() if k!='mapping'} for c,_,_ in actual])
 with (HERE/'r_mapping_design.csv').open('w',encoding='utf-8',newline='') as f:
  fs=['model','chain_length_m','A_G_mm2','A_E_mm2','D_mm2','A_R_target_mm2','sigma_translation_mm','sigma_rotation_rad','expected_P_R']; w=csv.DictWriter(f,fieldnames=fs); w.writeheader(); w.writerows([{'model':k,**v} for k,v in inner['mapping'].items()])
 (HERE/'optimizer_summary.json').write_text(json.dumps({'candidate_count':len(candidates),'actual_count':len(actual),'selected':chosen,'inner':{k:inner[k] for k in ('A0_mm2','pc','mean_P_R','max_P_R','min_P_R')},'status':'ACTUAL_CANDIDATE_SELECTED'},ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); print(json.dumps({'selected':chosen,'inner':{k:inner[k] for k in ('A0_mm2','pc','mean_P_R','max_P_R','min_P_R')}},ensure_ascii=False,indent=2))
if __name__=='__main__': main()


