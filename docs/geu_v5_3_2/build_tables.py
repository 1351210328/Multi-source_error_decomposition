import csv,json,ast
from pathlib import Path
here=Path(__file__).resolve().parent
# cross-robot mapping
manifest=json.loads((here.parent/'geu_v5_3_1'/'split_manifest_v531.json').read_text(encoding='utf-8'))
mapj=json.loads((here/'generation_parameter_protocol.json').read_text(encoding='utf-8'))
by=mapj['parameters']['r_covariance_by_model']; rows=[]
for item in manifest['models']:
 name=item['model']; r=by[name]; rows.append({'model':name,'asset':item.get('asset_path',''),'signature':item['signature'],'structure':item['structure'],'partition':item['partition'],'chain_length_m':item.get('chain_length_m',''),'sG':mapj['parameters']['sG'],'sE':mapj['parameters']['sE'],'alpha':mapj['parameters']['alpha'],'beta_rad':mapj['parameters']['beta_rad'],'dref_rad':mapj['parameters']['dref_rad'],'A_G_mm2':r.get('D_mm2',''),'A_R_target_mm2':r.get('A_R_target_mm2',''),'sigma_translation_mm':r['sigma_translation_mm'],'sigma_rotation_rad':r['sigma_rotation_rad'],'expected_P_R':r['expected_P_R']})
with (here/'cross_robot_parameter_mapping.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# stiffness ranges scaled from v5.3 table
old=list(csv.DictReader((here.parent/'geu_v5_3'/'elastic_candidate_ranges.csv').open(encoding='utf-8')))
active={x['model'] for x in manifest['models']}; scale=0.00118/mapj['parameters']['dref_rad']; out=[]
for row in old:
 if row.get('model') not in active: continue
 x={'model':row['model'],'dref_rad':mapj['parameters']['dref_rad'],'scale_from_v53':scale,'status':row.get('status','')}
 for k,v in row.items():
  if '_K_' in k:
   try:
    vals=ast.literal_eval(v); x[k]=json.dumps([float(z)*scale for z in vals],separators=(',',':'))
   except Exception: x[k]=v
 out.append(x)
with (here/'elastic_candidate_ranges.csv').open('w',encoding='utf-8',newline='') as f:
 fs=list(out[0]); w=csv.DictWriter(f,fieldnames=fs); w.writeheader(); w.writerows(out)
print(len(rows),len(out))

