"""Re-evaluate saved baseline weights on labelled DEVELOPMENT rows, no locked access."""
import json
import torch
import numpy as np
from real_data import BASE,ROBOTS,frozen_manifest,read_records,describe
from env_check import environment
from ensemble import prediction_paths
import gtpn,gtpn_ur5
m=frozen_manifest();raw=read_records();torch.set_num_threads(2);out={}
for r in ROBOTS:
    d=prediction_paths(r,17)['17'];cfg=json.loads((d/'config.json').read_text())
    ids=m[r]['partitions']['development'];q=np.array([raw[r][i]['q'] for i in ids]);saved=np.load(d/'development.npz')
    assert list(saved['ids'])==ids
    w=torch.load(d/'weights.pt',map_location='cpu',weights_only=True)
    model=gtpn.GTPN().eval();model.load_state_dict(w['state_dict'])
    token=gtpn_ur5.vector_input(q) if r=='UR5' else gtpn.vector_input(q,describe(r),np.array(cfg['flange_to_tcp_m']))
    with torch.no_grad():estimate=model(*map(torch.from_numpy,token)).numpy()*np.array(w['target_scale'])+np.array(w['target_mu'])
    err=float(np.max(abs(estimate-saved['pred'])))
    if err>3e-6:raise ValueError((r,err))
    out[r]=err
print(json.dumps({'split':'development','max_absolute_model_replay_delta_mm':out,'runtime':environment()},indent=1))
