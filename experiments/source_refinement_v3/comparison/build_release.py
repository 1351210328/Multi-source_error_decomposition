"""Freeze research selection and test the standalone public predictor before releasing test scores."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys
import tempfile

STAGE=Path(__file__).resolve().parents[1]
FULL=STAGE.parent/"full_coverage_v2"
ROOT=STAGE.parents[1]
sys.path.insert(0,str(FULL/"evaluation/portable_release_v1"))
import release as predecessor

def main():
    cli=argparse.ArgumentParser();cli.add_argument("--research",type=Path,required=True);cli.add_argument("--original-code-dir",type=Path,required=True)
    a=cli.parse_args();decision=predecessor.read(a.research);chosen=decision["champion"]
    ck=ROOT/chosen["checkpoint"];code=a.original_code_dir.resolve();name=chosen["name"]+"_e"+str(chosen["epoch"])
    if predecessor.digest(ck)!=chosen["sha256"]:raise ValueError("Selection weights changed")
    dest=STAGE/"models"/name;dest.parent.mkdir(parents=True,exist_ok=True)
    with (dest.parent/"operator.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(name=name,scope="frozen development-only choice prior to final independent test",
            weights_sha256=predecessor.digest(ck),snapshot_sha256=predecessor.digest(a.research),
            python_sources={str(f.relative_to(code)):predecessor.digest(f) for f in sorted(code.rglob("*.py"))})
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                work=Path(temp)/"work";work.mkdir()
                bundle=Path(temp)/"bundle"
                predecessor.materialize(bundle,code,ck,identity,work)
                bundle.rename(dest)
        if predecessor.read(dest/"provenance.json")["identity"]!=identity:raise ValueError("Research package mismatch")
        proof=predecessor.read(dest/"interface_acceptance.json")
        if not proof["passed"] or not predecessor.valid_package(dest):raise ValueError("Portable interface verification failed")
        results=dict(candidate=name,checkpoint=str((dest/"best.pt").relative_to(ROOT)),code_dir=str((dest/"code").relative_to(ROOT)),
            checkpoint_sha256=identity["weights_sha256"],code_files_sha256=identity["python_sources"],
            research_sha256=identity["snapshot_sha256"],package_manifest_sha256=predecessor.digest(dest/"manifest.json"),
            known_base_installation_max=proof["observed_base_installation_max"])
        predecessor.atomic(STAGE/"selection/research_artifact.json",results);print(name,results["checkpoint_sha256"],flush=True)
if __name__=="__main__":main()

