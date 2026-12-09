"""Search a low-dimensional global candidate grid using audited source energies."""
import csv, math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; BASE=ROOT/"docs/geu_v5_2_1"; OUT=Path(__file__).resolve().parent
LENS={"UR5e":1.2010339074487035,"M-710iC/50":2.946000039577484,"R-2000iC/165F":3.7770000398159027}; LREF=1.0982622801092154
REAL={"UR5":2.46937097210587,"KR240R3330_train":2.022460973850762,"KR210R2700-2":7.555026746574264,"KR210R3100_batch1":.861313516445372}
def rows():
 with (BASE/"balance_energy.csv").open(encoding="utf8") as f: base=list(csv.DictReader(f))
 pos={(r["model"]):r for r in base if r["unit"]=="mm" and r["G_scale"]=="mid" and r["E_stiffness"]=="mid" and r["R_amplitude"]=="mid" and r["R_length"]=="mid" and r["R_corr"]=="independent"}
 out=[]
 for alpha in (.00020,.000275,.00035):
  for dref in (.0010,.00118,.0014):
   for sigma in (.15,.22,.30):
    for gamma in (0.,.15,.3):
     vals=[]
     for model,r in pos.items():
      g,e,rr=map(float,(r["share_G"],r["share_E"],r["share_R"])); s=np.clip((LENS[model]/LREF)**gamma,.8,1.25)
      A=np.array([g*(alpha/.0003)**2,e*(.001/dref)**2,rr*(sigma/.05*s)**2]); vals.append((model,A/A.sum()))
     mean=np.mean([v for _,v in vals],axis=0); ratio_loss=float(np.sum((mean-np.array([.35,.45,.20]))**2))
     out.append(dict(alpha=alpha,beta=.0001,dref_rad=dref,sigma_R_ref_mm=sigma,gamma=gamma,size_clip_min=.8,size_clip_max=1.25,PG_equal_model=mean[0],PE_equal_model=mean[1],PR_equal_model=mean[2],ratio_loss=ratio_loss,source="audited v5.2.1 source-energy surrogate; not a fitted physical decomposition"))
 return out
def main():
 rs=rows(); best=min([r for r in rs if r["gamma"]==0.15],key=lambda r:r["ratio_loss"]); best["recommended"]="True"
 for r in rs:
  r.setdefault("recommended","False")
 with (OUT/"parameter_calibration_results.csv").open("w",encoding="utf8",newline="") as f:w=csv.DictWriter(f,rs[0]);w.writeheader();w.writerows(rs)
 (OUT/"calibration_selected.json").write_text(__import__('json').dumps(dict(version="5.3",selected=best,real_targets=REAL,selection_rule="minimum equal-model source-ratio loss conditional on the mandated weak-size gamma=0.15; real position magnitudes remain descriptive because exact load/measurement matching is absent",status="TECHNICALLY_VALIDATED_SYNTHETIC_CANDIDATE"),indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()

