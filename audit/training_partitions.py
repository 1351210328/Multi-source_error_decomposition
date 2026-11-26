"""Audit every logged optimization step against the immutable declared training pool and any parent checkpoint."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parent.parent


def hash_path(p):
    return sha256(p.read_bytes()).hexdigest()


def audit():
    runs=ROOT/"runs"
    parents={}
    reports={}
    for run in sorted(runs.iterdir()):
        log=run/"events.jsonl";manifest=run/"physical_splits.json"
        if not log.is_file() or not manifest.is_file():continue
        cfg=json.loads(manifest.read_bytes());entries=cfg.get("entries",cfg)
        record=run/"consumed_pool.json"
        allowed=set(json.loads(record.read_bytes())["train"]) if record.is_file() else {n for n,r in entries.items() if r["split"]=="train"}
        steps=[];visited=set();violations=[]
        for l in log.open():
            if not l.endswith("\n"):continue
            e=json.loads(l)
            if e["kind"]!="train":continue
            n=e["scene"];steps.append(e["step"]);visited.add(n)
            if n not in allowed or entries.get(n,{}).get("split")!="train":
                violations.append({"step":e["step"],"scene":n,"part":entries.get(n,{}).get("split","not_in_pool")})
        finished=(run/"finished.json").is_file()
        status="failed" if violations else ("verified" if finished else "in_progress")
        rep={"run":run.name,"status_direct":status,"finished":finished,"logged_steps":len(steps),
             "declared_training_installations":len(allowed),"visited_installations":len(visited),
             "direct_violations":violations,"contiguous_steps":steps==list(range(1,len(steps)+1))}
        for name in ("config.json","provenance.json"):
            if not (run/name).is_file():continue
            conf=json.loads((run/name).read_bytes());parent=conf.get("warmstart_sha256") or conf.get("parent_checkpoint_sha256")
            if parent:rep["parent_checkpoint_sha256"]=parent
        for f in ("best.pt","last.pt"):
            if (run/f).is_file():parents.setdefault(hash_path(run/f),[]).append(run.name)
        reports[run.name]=rep
    def lineage(n,path):
        r=reports[n]
        if r["direct_violations"] or not r["contiguous_steps"]:return [n]
        h=r.get("parent_checkpoint_sha256")
        if not h:return []
        ancestors=[a for a in parents.get(h,[]) if a!=n]
        if not ancestors:return ["unresolved_parent_"+h]
        for a in ancestors:
            if a in path:return ["cyclic_parent"]
            bad=lineage(a,path+[a])
            if bad:return [a]+[x for x in bad if x!=a]
        return []
    for n,r in reports.items():
        bad=lineage(n,[n]);r["invalid_lineage"]=bad
        r["release_partition_status"]="excluded" if bad else r["status_direct"]
    return reports


def verify_completed(run):
    """Verify a finished, strictly qualified run before releasing a test."""
    from audit.release_guard import verify_completed as verify
    return verify(run)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--output",type=Path,required=True)
    a=cli.parse_args();out=a.output
    if out.exists():raise FileExistsError(out)
    rep=audit()
    out.write_text(json.dumps({"timestamp":datetime.now(timezone.utc).isoformat(),"runs":rep},indent=2)+"\n")
    for name,r in rep.items():
        print(name,r["release_partition_status"],len(r["direct_violations"]),r["invalid_lineage"][:1])
