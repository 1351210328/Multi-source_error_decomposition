"""Time the production public-input path, including validation, conditioning and JSON-ready values."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys
import time
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"production"),str(ROOT/"experiments"/"v001")]
from audit.training_partitions import verify_completed
from cohort import stratified
from fast_scene import load_scene
from inference.predict import FrozenScenePredictor


def sample_time(function,repeats):
    function()
    times=[]
    for k in range(repeats):
        then=time.perf_counter_ns()
        function()
        times.append((time.perf_counter_ns()-then)/1.e6)
    return {"median_ms":statistics.median(times),"minimum_ms":min(times),"repeats":len(times)}


def main(run,out):
    proof=verify_completed(run);torch.set_num_threads(1)
    net=FrozenScenePredictor(run/"best.pt")
    snapshot=ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json"
    cohort=json.loads(snapshot.read_bytes())
    sid=stratified(cohort["entries"],"development",1,733)[0]
    scene=load_scene(sid,"scene",root=Path(cohort["physical_root"]))
    points=[]
    for profile in ("full","position_only"):
        for n in (8,64):
            public=scene.sample_task(n_support=n,n_query=64,seed=53,profile=profile,support_poses=n//2)["inputs"]
            exposure=sample_time(lambda:net.condition(public),8)
            cache=net.condition(public)
            for count in (1,16,64):
                block=dict(public,query=public["query"][:count])
                a=net.predict(block);b=net.predict(block,cache)
                if a!=b:raise ValueError("Support caching changed a public prediction")
                points.append({"profile":profile,"support_records":n,"queries":count,"condition":exposure,
                               "uncached":sample_time(lambda:net.predict(block),10),
                               "cached":sample_time(lambda:net.predict(block,cache),10)})
    cpu=next((l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")),"unknown")
    with out.open("x") as f:json.dump({"checkpoint_sha256":proof["weights_sha256"]["best.pt"],"model":run.name,
           "device":"CPU","cpu":cpu,"threads":1,"torch":str(torch.__version__),"scene":sid,"robot":cohort["entries"][sid]["model"],
           "scope":"wall time in a shared laboratory server; includes public validation and output materialization",
           "pytorch_interpreter":sys.executable,"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"settings":points},f,indent=2)


if __name__=="__main__":
    c=ArgumentParser();c.add_argument("--run",type=Path,required=True);c.add_argument("--output",type=Path,required=True)
    a=c.parse_args();main(a.run,a.output)
