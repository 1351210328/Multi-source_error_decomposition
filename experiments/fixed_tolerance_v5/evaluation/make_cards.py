"""Translate the two families' immutable reports to the common development selection table."""
import json
from pathlib import Path
import hashlib
from test_frozen import HERE
def read(path):return json.loads(path.read_bytes())
def export(path,name,ck,code,result,source):
    rec=dict(name=name,checkpoint=str(ck.resolve()),code=str(code.resolve()),metrics=result,
             experiment_selection=str(source.resolve()),selection_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    path.write_text(json.dumps(rec,indent=2,allow_nan=False))
def main():
    root=HERE.parent
    ds=HERE/'cards';ds.mkdir(exist_ok=True)
    co=root/'consensus';src=co/'development_selection.json';res=read(src)
    for k,v in res['methods'].items():
        if k in ('v4','off'):continue
        ck=co/'candidates'/(k+'.pt')
        if not ck.exists():raise ValueError(ck)
        export(ds/('consensus_'+k+'.json'),'consensus_'+k,ck,co/'code',v,src)
    co=root/'model/constrained';src=co/'selection.json';res=read(src)
    k=res['chosen'];ck=co/'best.pt'
    if k and ck.exists():
        export(ds/('constrained_'+str(k)+'.json'),'constrained_'+str(k),ck,co/'code',res['methods'][k],src)
if __name__=='__main__':main()

