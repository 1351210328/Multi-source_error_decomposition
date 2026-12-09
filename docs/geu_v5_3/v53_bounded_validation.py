"""Small v5.3 validation using frozen 400-q grids and candidate G/E solver."""
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
V521=ROOT/"docs/geu_v5_2_1"; V5=ROOT/"docs/geu_v5"; OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(V521),str(V5),str(ROOT/"docs/geu_v5_2")]
from candidate_cases import setup_candidate,ge_case
from field_cases import models
from random_field import Field,sample
from observations import labels
from geu_v5.physics import chart_exp
from geu_v5.installation import MODES
def main():
 stages={s["path"]:s for s in map(json.loads,(V521.parent/"geu_v5_1/stage_mass.jsonl").read_text().splitlines())}
 lref=1.0982622801092154; lengths=(.30,.36,.42,.48,.54,.60); sig0=.22; gamma=.15
 chain_len={"UR5e":1.2010339074487035,"M-710iC/50":2.946000039577484,"R-2000iC/165F":3.7770000398159027}
 rows=[]
 for idx,name in enumerate(("UR5e","M-710iC/50","R-2000iC/165F")):
  (group,model),=[x for x in models() if x[1]["label"]==name]
  size=np.clip((chain_len[name]/lref)**gamma,.8,1.25)
  cov=np.diag([sig0*size]*3+[.0001]*3)**2
  spec=Field("matern32",lengths,tuple(map(tuple,cov)))
  for slot in range(4):
   case=setup_candidate(model,group,stages[group["path"]],slot)
   grid=np.load(V521.parents[2]/"geu-v5.2.1-targeted"/"field-grids"/f"grid_{idx}_{slot}.npz")
   q,b=grid["q"],grid["bounds"]; t00,g,e,diag=ge_case(case,q)
   r=sample(q,b,MODES,spec,global_seed=10523,representative=group["signature"],slot=slot)
   truth,pose=labels(t00,g,e,r); p0=t00[:,:,:3,3]
   tg=chart_exp(g)@t00; te=chart_exp(e)@t00; tr=chart_exp(np.broadcast_to(r[:,0,:][:,None,:],g.shape))@t00
   arr={k:np.linalg.norm(x[:,:,:3,3]-p0,axis=-1) for k,x in [("G",tg),("E",te),("R",tr),("total",pose[:,:,0])]}
   ag={k:float(np.mean(v*v)) for k,v in arr.items()}; den=ag["G"]+ag["E"]+ag["R"]
   rows.append(dict(model=name,slot=slot,configurations=400,conditions=2400,observations=7200,lengths="|".join(map(str,lengths)),gamma=gamma,scale=size,sigma_R_translation_mm=sig0*size,sigma_R_rotation_rad=.0001,G_position_rms_mm=1000*np.sqrt(ag["G"]),E_position_rms_mm=1000*np.sqrt(ag["E"]),R_position_rms_mm=1000*np.sqrt(ag["R"]),total_position_rms_mm=1000*np.sqrt(ag["total"]),P_G=ag["G"]/den,P_E=ag["E"]/den,P_R=ag["R"]/den,solver_status=diag["status"],max_d_rad=max(diag["dmax_per_joint_rad"])))
 with (OUT/"v53_bounded_validation.csv").open("w",encoding="utf8",newline="") as f:
  w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
if __name__=="__main__": main()


