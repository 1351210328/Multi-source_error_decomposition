"""Reproducible episode schedules, artifact hashes and checkpoint-compatible class loading."""
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "experiments/full_coverage_v2"
COHORT = ROOT / "experiments/scale_plan_v1/strict_standard/physical_cohort.json"
MILESTONE = ROOT / "milestones/01_v012_839_s41"
STAGES = ("train", "development", "calibration", "test")
SOURCES = ("installation", "joint", "payload", "unknown")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".partial.{os.getpid()}")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    os.replace(tmp,path)


def seed_of(*parts):
    return int.from_bytes(sha256("|".join(map(str,parts)).encode()).digest()[:6],"big")


def schedule(sid, epoch, seed, mode="train"):
    # A second training traversal changes the view of every physical installation.
    frame=("scene","actual_base")[(seed_of(sid,seed,"frame")+epoch)%2]
    rng=random.Random(seed_of(mode,seed,epoch,sid))
    budget=rng.choice((8,16,32,64))
    profile=rng.choices(("full","position_only","mixed","scene_hidden","load_hidden","orientation_hidden"),
                         weights=(20,25,15,15,15,10),k=1)[0]
    poses=budget//2 if rng.random()<.4 else budget
    return frame,profile,budget,poses,seed_of(sid,seed,mode,epoch,"support")


def data_api(snapshot):
    # Archived adapter still reads the physically frozen project dataset.
    sys.path[:0]=[str(snapshot/"protocol"),str(ROOT/"production"),str(ROOT)]
    from data import full_coverage as fc
    fc.PROJECT=ROOT;fc.PRODUCTION=ROOT/"production";fc.ROOT=ROOT/"production/strict_v1"
    fc.MANIFEST=fc.ROOT/"freeze_audit_v1/standard4300.jsonl"
    from data.coverage import CoverageRecorder
    return fc,CoverageRecorder


def model_class(folder):
    sys.path.insert(0,str(ROOT))
    from inference.predict import load_model_class
    return load_model_class(folder)

