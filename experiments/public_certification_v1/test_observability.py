"""Cover disconnected load components, unknown first moments and scale anchors."""
from copy import deepcopy
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from inference.observability import certify


def field(value,mask):return {"value":value,"observed_mask":mask}
def load(m,c=None):return {"mass_kg":field(m,int(m is not None)),"com_flange_mm":field(c,int(c is not None))}
def record(flag):return {"status":"observed" if flag else "imputed","observed_mask":int(flag),"completed_value":2.,"estimate":2.}
def invoke(masses,com,has_c,positive_external=None):
    groups={k:load(masses[k],com.get(k)) for k in masses}
    if positive_external is not None:groups["query_only"]=load(positive_external)
    coeff=field([.0001,None,None,None,None,None],[1,0,0,0,0,0]) if has_c else field(None,0)
    inp={"load_groups":groups,"scene":{"joint_compliance_rad_per_nm":coeff},"support":
         [{"load_group":t,"command_joint_deg":[i,0,0,0,0,0]} for i,group in enumerate([["a","b"],["c","d"]]) for t in group]}
    out={"total":object(),"parts":object(),"completion":{"scene":{"joint_compliance_rad_per_nm":{
         "status":["observed" if has_c and j==0 else "imputed" for j in range(6)],"observed_mask":coeff["observed_mask"],"completed_value":[.0001]*6}},
         "load_groups":{t:{"mass_kg":record(v["mass_kg"]["observed_mask"])} for t,v in groups.items()}}}
    value,flags=certify(inp,out,paired=True)
    assert value["total"] is out["total"] and value["parts"] is out["parts"]
    return {t:v["mass_kg"]["status"] for t,v in value["completion"]["load_groups"].items()},flags


m={k:None for k in "abcd"}
states,flags=invoke(m,{},False,7.)
assert flags["unanchored_mass_compliance_scale"] and all(states[t]=="unresolved" for t in m)
states,flags=invoke(dict(m,a=0.),{},False)
assert states["a"]=="observed" and states["b"]=="unresolved" and flags["unanchored_mass_compliance_scale"]
states,flags=invoke(dict(m,a=0.),{},True)
assert states=={"a":"observed","b":"imputed","c":"unresolved","d":"unresolved"} and not flags["unanchored_mass_compliance_scale"]
states,flags=invoke(m,{"c":[0,0,40],"d":[0,0,60]},True)
assert states=={"a":"unresolved","b":"unresolved","c":"imputed","d":"imputed"}
print("4 passed; known zero fixes an additive contrast gauge; a nonzero reference fixes the multiplicative scale.")

