"""Check what Table 3 D-H means imply; preserve absence of original test split / metrics code."""
import json
from pathlib import Path
import numpy as np
from real_data import BASE,read_records,frozen_manifest
from baselines import dh
def run():
    m=frozen_manifest()['UR5'];r=read_records()['UR5'];out={'reference_dh_mean_mm':[1.1117,1.0532,.9067],'table3_gtpn_mean_mm':[.1911,.1953,.1735],'scope':'No real test labels. The original prediction residual arrays and exact aggregation code are missing.'}
    for split in ('pool','development'):
        k=m['partitions'][split];q,p,y=(np.stack([r[i][s] for i in k]) for s in ('q','p','y'));e=p+y-dh(q)[0][:,:3,3]
        out[split]={'n_records':len(k),'signed_xyz_mm':e.mean(0).tolist(),'componentwise_absolute_xyz_mm':abs(e).mean(0).tolist()}
    print(json.dumps(out,indent=2))
if __name__=='__main__':run()
