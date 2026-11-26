"""Choose a research model from genuinely trained candidates using the precommitted development-only rule."""
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
from common import digest,read,write
from methods import STAGE,ROOT,OLD

def ratios(result,ref):
    def endpoints(doc):
        s=doc["summary"]
        return np.array([s["by_mechanism"]["flex"]["response"][2][0],s["by_mechanism"]["flex"]["response"][3][0],
                         np.mean([v[0] for v in s["all"]["absolute"]])])
    a,b=endpoints(result),endpoints(ref)
    if min(b)<=0 or not np.isfinite([a,b]).all():raise ValueError("Invalid endpoint denominator")
    return a.tolist(),b.tolist(),(a/b).tolist()

def main():
    p=argparse.ArgumentParser();p.add_argument("--registry",type=Path,action="append",required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--research-lock",action="store_true");args=p.parse_args()
    if (STAGE/"selection/locked.json").exists():raise ValueError("A final test decision already exists")
    rule=STAGE/"selection/rule.json";limit=read(rule)["constraints"];table=[];identity=set()
    for registry in args.registry:
        register=read(registry)
        for name in register["methods"]:
            out=STAGE/"model/runs"/name;receipt=read(out/"done.json");ref=read(out/"parent_development.json")
            for e in register["candidate_epochs"]:
                path=out/f"epoch_{e}.pt";ev=out/f"epoch_{e}_dev.json"
                if receipt["weight_sha256"][path.name]!=digest(path) or (name,e) in identity:raise ValueError("Unaudited or duplicate candidate")
                identity.add((name,e));a,b,r=ratios(read(ev),ref)
                table.append(dict(name=name,epoch=e,absolute=a,parent=b,ratios=r,eligible=max(r[:2])<limit["strict_max_each_primary_ratio"] and r[2]<=limit["max_development_all_absolute_position_ratio"],
                           checkpoint=str(path.relative_to(ROOT)),sha256=digest(path),dev_sha256=digest(ev),registry_sha256=digest(registry)))
    good=[t for t in table if t["eligible"]]
    good.sort(key=lambda t:(max(t["ratios"][:2]),sum(t["ratios"][:2])/2,t["ratios"][2],t["name"],t["epoch"]))
    champion=good[0] if good else None
    result=dict(rule_sha256=digest(rule),selector_sha256=digest(Path(__file__)),endpoints=["payload flex response mm","unknown flex response mm","mean 4-source absolute position mm, all mechanisms"],candidates=table,champion=champion)
    if args.research_lock and not champion:raise ValueError("No eligible research champion")
    if args.output.exists() and read(args.output)!=result:raise ValueError("Refusing changed existing selection")
    if not args.output.exists():write(args.output,result)
    print("eligible",len(good),"selected",None if champion is None else (champion["name"],champion["epoch"],champion["ratios"]),flush=True)
if __name__=="__main__":main()

