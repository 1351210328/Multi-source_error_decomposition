"""Audit project real robot observations without mutating historical files."""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
REAL=ROOT/'03_数据与实验'
OUT=Path(__file__).resolve().parent

RAW=[
 ('UR5_all','数据集/UR5_all.csv','UR5','position_only','calibration_descriptive'),
 ('KR240R3330_train','数据集/kuka_kr240r3330_train.csv','KUKA KR240 R3330','position_only','calibration_descriptive'),
 ('KR240R3330_test','数据集/kuka_kr240r3330_test.csv','KUKA KR240 R3330','position_only','historical_test_not_independent'),
 ('KR210R2700-2','数据集/KR210 R2700-2_data_all.csv','KUKA KR210 R2700-2','position_only','calibration_descriptive'),
 ('KR210R3100_batch1','数据集/KR210-R3100-CSV/建模数据1.csv','KUKA KR210 R3100','position_only','calibration_descriptive'),
 ('KR210R3100_batch2','数据集/KR210-R3100-CSV/建模数据2.csv','KUKA KR210 R3100','position_only','calibration_descriptive'),
 ('KR210R3100_batch3','数据集/KR210-R3100-CSV/建模数据3.csv','KUKA KR210 R3100','position_only','calibration_descriptive'),
 ('KR210R3100_batch4','数据集/KR210-R3100-CSV/建模数据4.csv','KUKA KR210 R3100','position_only','calibration_descriptive'),
 ('KR210R3100_concat','数据集/KR210-R3100-CSV/建模数据_x1x2x3.csv','KUKA KR210 R3100','position_only','duplicate_aggregate_not_independent'),
 ('KR210R3100_extra','数据集/KR210-R3100-CSV/建模数据潘.csv','KUKA KR210 R3100','position_only','narrow_auxiliary_not_independent'),
]

def read(path):
 with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def stats(rows):
 h=rows[0].keys(); jn=['1','2','3','4','5','6'] if '1' in h else ['a1','a2','a3','a4','a5','a6']
 e=np.array([[float(r['x-real'])-float(r['x']),float(r['y-real'])-float(r['y']),float(r['z-real'])-float(r['z'])] for r in rows])
 n=np.linalg.norm(e,axis=1);j=np.array([[float(r[x]) for x in jn] for r in rows]); seq=[r.get('Sequence','') for r in rows]
 exact=len(rows)-len({tuple(r.values()) for r in rows}); finite=bool(np.isfinite(e).all() and np.isfinite(j).all())
 return dict(n=len(rows),joint_columns='|'.join(jn),joint_min_deg=json.dumps(j.min(0).round(6).tolist()),joint_max_deg=json.dumps(j.max(0).round(6).tolist()),sequence_unique=len(set(seq)),duplicate_rows=exact,finite=finite,dx_mean_mm=e[:,0].mean(),dy_mean_mm=e[:,1].mean(),dz_mean_mm=e[:,2].mean(),dx_sd_mm=e[:,0].std(ddof=1),dy_sd_mm=e[:,1].std(ddof=1),dz_sd_mm=e[:,2].std(ddof=1),position_mean_norm_mm=n.mean(),position_rms_mm=float(np.sqrt(np.mean(n*n))),position_p10_mm=np.percentile(n,10),position_p25_mm=np.percentile(n,25),position_p50_mm=np.percentile(n,50),position_p75_mm=np.percentile(n,75),position_p90_mm=np.percentile(n,90),position_p95_mm=np.percentile(n,95),position_p99_mm=np.percentile(n,99),position_max_mm=n.max(),cov_xx_mm2=np.cov(e,rowvar=False)[0,0],cov_yy_mm2=np.cov(e,rowvar=False)[1,1],cov_zz_mm2=np.cov(e,rowvar=False)[2,2],cov_xy_mm2=np.cov(e,rowvar=False)[0,1],cov_xz_mm2=np.cov(e,rowvar=False)[0,2],cov_yz_mm2=np.cov(e,rowvar=False)[1,2],has_orientation=all(x in h for x in ('TPC_Rx','TPC_Ry','TPC_Rz')),has_payload=False,has_repeat_id=False,measurement_device='undocumented; project audit says stereo or laser, logical dataset attribution unavailable',coordinate_frame='robot base for actual and nominal XYZ per project audit',nominal_actual_relation='actual XYZ minus commanded/nominal XYZ',finite_fields=finite)

def main():
 rows=[]
 for name,rel,model,fields,role in RAW:
  p=REAL/rel; x=stats(read(p)); x.update(dataset_id=name,path=str(p.relative_to(ROOT)).replace('\\','/'),robot_model=model,fields=fields,role=role,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),source_rows=x['n'])
  rows.append(x)
 out=OUT/'real_error_statistics.csv';
 with out.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
 inv=[]
 for r in rows:
  inv.append(dict(dataset_id=r['dataset_id'],path=r['path'],robot_model=r['robot_model'],rows=r['n'],joint_configuration='six joint angles in degrees',nominal_tcp='XYZ command columns x,y,z',measured_tcp='XYZ columns x-real,y-real,z-real',orientation_available=r['has_orientation'],payload_available=False,repetition_identifier='none; Sequence is an index/sequence field and does not identify repeated arrivals',base_frame='robot base',units='joint degrees; position mm',measurement_device=r['measurement_device'],calibration_or_compensation='measurement may include unrecorded registration/calibration; numeric matrix unavailable',historical_role=r['role'],independent_for_v53='false'))
 with (OUT/'real_dataset_inventory.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,inv[0]);w.writeheader();w.writerows(inv)
 split={'version':'5.3','policy':'real observations are calibration/descriptive unless a separately recorded independent acquisition exists','calibration':[r['dataset_id'] for r in rows if 'calibration' in r['role']], 'historical_test_not_independent':['KR240R3330_test','V9_real_cases'], 'excluded_duplicates':['KR210R3100_concat'], 'independent_test':[], 'reason':'UR5/KUKA records were already used in V8/V9 analysis or lack an acquisition manifest. No honest independent real test block is available for parameter approval.'}
 (OUT/'real_dataset_split_manifest.json').write_text(json.dumps(split,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 mapping=[
  ('UR5_all','UR5','UniversalRobots/ur5/ur5.usd','exact_nominal_model','UR5 not UR5e; position only; no load/repeat metadata'),
  ('KR210R2700-2','KUKA KR210 R2700-2','Kuka/KR210_L150/kr210_l150.usd','partial_model_reference','suffix/reach differs from KR210 L150; reference only'),
  ('KR210R3100_batch1','KUKA KR210 R3100','Kuka/KR210_L150/kr210_l150.usd','partial_model_reference','suffix/reach differs; reference only'),
  ('KR240R3330_train','KUKA KR240 R3330','', 'unmatched_model_reference','not a frozen representative'),
  ('KR240R3330_test','KUKA KR240 R3330','', 'unmatched_model_reference','historical test and not parameter fitting'),
  ('V9_real_cases','UR5; R2700; R3100; R3330; KR300','', 'derived_evaluation_only','no raw rows, model metrics only'),
 ]
 with (OUT/'real_to_virtual_robot_mapping.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['real_dataset_id','real_model','virtual_asset','mapping_status','limitation']);w.writerows(mapping)
if __name__=='__main__':main()


