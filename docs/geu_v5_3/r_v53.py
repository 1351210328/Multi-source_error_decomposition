"""Final v5.3 R candidate. It wraps the frozen v5.2 Matérn sampler."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"geu_v5_2"))
from random_field import Field
LONG_LENGTH=(.30,.36,.42,.48,.54,.60)
R_TRANSLATION_REF_MM=.22
R_ROTATION_STD_RAD=.0001
R_GAMMA=.15
R_SIZE_CLIP=(.8,1.25)
REFERENCE_LENGTH_M=1.0982622801092154

def size_scale(chain_length_m):
 if not np.isfinite(chain_length_m) or chain_length_m<=0: raise ValueError("positive chain length required")
 return float(np.clip((chain_length_m/REFERENCE_LENGTH_M)**R_GAMMA,*R_SIZE_CLIP))

def final_field(chain_length_m):
 s=size_scale(chain_length_m)
 sigma=np.array([R_TRANSLATION_REF_MM*s]*3+[R_ROTATION_STD_RAD]*3)
 return Field("matern32",LONG_LENGTH,tuple(map(tuple,np.diag(sigma*sigma))))

def protocol():
 return dict(kernel="matern32",length=list(LONG_LENGTH),translation_std_reference_mm=R_TRANSLATION_REF_MM,rotation_std_rad=R_ROTATION_STD_RAD,gamma=R_GAMMA,reference_length_m=REFERENCE_LENGTH_M,size_clip=list(R_SIZE_CLIP),covariance="diag(sigma**2)",load_invariant=True,repeat_field_independent=True,status="SYNTHETIC_PROPOSED")
