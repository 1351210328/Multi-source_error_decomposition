"""Validate exact nominal chain independently of measured labels, even for few-shot TCP."""
from real_data import *
import json
summary={}
raw=read_records();m=frozen_manifest()
for c in models:
    rows=raw[c]; dev=m[c]['partitions']['development']
    summary[c]={}
    for n in BUDGETS:
        summary[c][str(n)]=[]
        for s in SEEDS:
            sup=m[c]['support_order'][str(s)][:n]
            lp=task_input(c,sup,dev,rows); r=lp['scene']['robot_nominal']; chain=describe(c)
            T=flange_fk(np.array([rows[k]['q'] for k in dev]),chain)
            pos=np.array([rows[k]['p'] for k in dev])/1000
            d=(T[:,:3,3]+T[:,:3,:3]@r['flange_to_tcp_m']-pos)*1000
            summary[c][str(n)].append({'support_seed':s,'tool_offset_mm':(1000*np.array(r['flange_to_tcp_m'])).tolist(),'vector_rmse_mm':float(np.sqrt(np.mean(np.sum(d*d,axis=1))))})
print(json.dumps(summary,indent=1))
