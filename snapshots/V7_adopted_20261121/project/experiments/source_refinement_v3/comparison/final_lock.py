"""Bind the selected model, separately trained controls, supplied observations and scoring code before blind access."""
import argparse
from pathlib import Path
import os
from common import digest,read,write
from methods import SOURCES,STAGE,ROOT,OLD
from registry import assemble

def spec(key,code,cp,kind,src=SOURCES,completion=True,preserve=False):
    return dict(key=key,code_dir=str(code.relative_to(ROOT)),checkpoint=str(cp.relative_to(ROOT)),family=kind,
        sources=list(src),completion=completion,fixed_parent_total=preserve)

def main():
    cli=argparse.ArgumentParser();cli.add_argument("--model-register",action="append",type=Path,required=True)
    cli.add_argument("--code-map",type=Path,required=True);args=cli.parse_args()
    selection=STAGE/"selection";base=read(selection/"research_artifact.json")
    mapping=read(args.code_map);extras=[]
    for name in ("set_parts","set_total","attention_parts"):
        r=STAGE/"comparison/fullset"/("attention_parts_v2" if name=="attention_parts" else name);finished=read(r/"finished.json");cp=r/"epoch_2.pt"
        audit=[read(r/f"coverage_audit_epoch_{k}.json") for k in (1,2)]
        if finished["weights"]["epoch_2.pt"]!=digest(cp) or any(x["passed"] is not True or x["distinct_physical_query_rows"]!=6024995 for x in audit):raise ValueError("Missing exhaustive training evidence")
        parts=name!="set_total";family="deterministic query-to-support scaled cross-attention conditional regression" if name=="attention_parts" else "full-row direct invariant conditional set regression"
        extras.append(spec(name+"_full",r/"code",cp,family,SOURCES if parts else (),parts))
    for name in ("original_point","original_delta","set_point","set_delta"):
        r=STAGE/"comparison/runs"/name;ck=r/"epoch_2.pt";done=read(r/"finished.json")
        if done["weights_sha256"]!=digest(ck):raise ValueError("Missing paired control training receipt")
        extras.append(spec(name,r/"code",ck,"matched full parent and gradient-based paired training: "+name))
    already=set()
    for register in args.model_register:
        config=read(register)
        for name in config["methods"]:
            if name in already:raise ValueError("Duplicate candidate")
            already.add(name)
            r=STAGE/"model/runs"/name;done=read(r/"done.json")
            code=ROOT/mapping.get(name,str((STAGE/"model/runtime").relative_to(ROOT)))
            epoch=max(config["candidate_epochs"]);cp=r/f"epoch_{epoch}.pt"
            if digest(cp)!=done["weight_sha256"][cp.name]:raise ValueError("Invalid paired source model")
            extras.append(spec(name,code,cp,"fixed total controlled source correction: "+name,preserve=True))
    extras.append(spec("selected",ROOT/base["code_dir"],ROOT/base["checkpoint"],"research winner from development",preserve=True))
    registry=assemble(extras);regpath=selection/"comparison_registry.json"
    if regpath.exists() and read(regpath)!=registry:raise ValueError("Registry has changed")
    if not regpath.exists():write(regpath,registry)
    s=STAGE/"comparison"
    locked={**base,"weights_sha256":base["checkpoint_sha256"],"allow_blind":True,"allow_external":True,
        "selection_reason":"Two flex development endpoints and absolute-source guard; blind/external never used",
        "native_population_sha256":{r:digest(STAGE/"pairs"/f"population_{r}.json") for r in ("train","development","blind")},
        "comparison_registry_path":str(regpath.relative_to(ROOT)),"comparison_registry_sha256":digest(regpath),"selection_rule_sha256":digest(selection/"rule.json"),
        "comparative_scoring_sha256":{p.name:digest(p) for p in (s/"common.py",s/"schedule.py",s/"score_panel.py",s/"summarize_panel.py")},
        "external_protocol_sha256":digest(STAGE/"external/frozen_protocol.json"),
        "external_status":"external scores additionally require completed internal blind, comparison, and external_unlock.json"}
    dest=selection/"locked.json"
    if dest.exists() and read(dest)!=locked:raise ValueError("Final lock already exists")
    if not dest.exists():write(dest,locked)
    print("Locked",len(registry["methods"]),base["candidate"],flush=True)
if __name__=="__main__":main()

