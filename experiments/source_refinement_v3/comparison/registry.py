"""Create a pinned capability table for complete common target scorecards."""
import argparse
from pathlib import Path
from common import digest,read,write
from methods import CATALOG,SOURCES,ROOT,STAGE,OLD,ARCHIVE

def add_net(table,key,code,checkpoint,family,source_names,completion,preserved=False):
    cp=Path(checkpoint).resolve();cd=Path(code).resolve()
    table[key]={"type":"checkpoint","family":family,"code_dir":str(cd.relative_to(ROOT)),"checkpoint":str(cp.relative_to(ROOT)),
         "checkpoint_sha256":digest(cp),"source_files":{p.name:digest(p) for p in cd.glob("*.py")},
         "sources":list(source_names),"completion":completion,"fixed_parent_total":preserved}
def assemble(additions):
    table={}
    for name,method in CATALOG.items():
        if name in ARCHIVE or name=="parent":
            cp=OLD/"epoch_2.pt" if name=="parent" else ARCHIVE[name]/"best.pt"
            add_net(table,name,cp.parent/"code",cp,method.family,method.sources,method.completion)
        else:table[name]={"type":"builtin","family":method.family,"sources":list(method.sources),"completion":method.completion}
    for spec in additions:
        add_net(table,spec["key"],ROOT/spec["code_dir"],ROOT/spec["checkpoint"],spec["family"],spec["sources"],
                spec["completion"],spec.get("fixed_parent_total",False))
    return {"methods":table,"builtin_source":{str(f.relative_to(ROOT)):digest(f) for f in (Path(__file__).with_name("methods.py"),ROOT/"experiments/v001/baselines.py",OLD/"code/robust_connection.py")},
            "scope":"Same native inputs; only model-native published targets included in the respective scorecard; orientation predictions from non-parametric support-only methods require orientation evidence."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--extras",type=Path);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    doc=assemble(read(a.extras) if a.extras else [])
    if a.output.exists() and read(a.output)!=doc:raise ValueError("Refusing replacement of an existing registry")
    if not a.output.exists():write(a.output,doc)

