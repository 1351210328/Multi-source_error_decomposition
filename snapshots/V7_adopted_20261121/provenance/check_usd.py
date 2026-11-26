from pathlib import Path
import sys,json
from pxr import Usd,Sdf,UsdPhysics
assets=Path(sys.argv[1]);kit=Path(sys.argv[2])
graph=json.loads(sys.stdin.read())
check={}
for name,r in sorted(graph.items()):
    stage=Usd.Stage.Open(str(assets/r['entry']))
    assert stage and stage.GetDefaultPrim(),name
    joints=sum(p.IsA(UsdPhysics.RevoluteJoint) for p in stage.Traverse())
    assert joints>=6,(name,joints)
    assert set(r['unresolved'])<={'OmniPBR.mdl'}
    if r['unresolved']:assert (kit/'core/Base/OmniPBR.mdl').is_file()
    check[name]={'native_default_prim':str(stage.GetDefaultPrim().GetPath()),'revolute_joints':joints}
print(json.dumps({'assets_opened':len(check),'models':check},indent=2))
