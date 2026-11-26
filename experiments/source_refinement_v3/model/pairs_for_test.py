import sys
import torch
from tools_model import HERE,STAGE
sys.path.insert(0,str(STAGE))
from pairs.dataset import load_pair

def enabled_task():
    for f in sorted((HERE/"inverse_cache_v2").glob("development_397*.pt")):
        data=torch.load(f,weights_only=True);stem=f.stem.split("_phys_",1)[-1]
        basefile,=list((HERE/"formal_cache").glob("development_397*phys_"+stem+".pt"))
        for e in torch.load(basefile,weights_only=True)["episodes"]:
            for j,side in enumerate(("a","b")):
                z,ev=data[e["id"]][j]
                if (z*ev[0]).norm()<.1:continue
                kw=dict(frame=e["frame"],profile=e["profile"],n_support=e["budget"],support_poses=32 if e["budget"]==64 else 16,n_query=24,seed=e["seed"],episode=0)
                return e,side,load_pair(e["parent"],e["variant"],**kw),(z,ev)
    raise ValueError("No activated native development data")

