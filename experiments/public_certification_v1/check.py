"""Regenerate public completion status for the 144 paired development conditions of a frozen candidate."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"production"),str(ROOT/"experiments"/"v001"),str(ROOT/"experiments"/"v002_support_study")]
from audit.training_partitions import verify_completed
from cohort import stratified
from fast_scene import load_scene
from support_design import SupportPanel
from inference.observability import certify


def main(run):
    proof=verify_completed(run)
    sys.path.insert(0,str(run/"code"))
    from model import SceneModel
    state=torch.load(run/"best.pt",weights_only=True,map_location="cpu")
    net=SceneModel(**state["model_kwargs"]).eval()
    net.load_state_dict(state["state_dict"])
    data=json.loads((ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json").read_bytes())
    names=stratified(data["entries"],"development",12,20261118)
    out=ROOT/"experiments"/"public_certification_v1"/run.name
    out.mkdir();counts={}
    with (out/"outcomes.jsonl").open("x") as log,torch.inference_mode():
        for sid in names:
            scene=load_scene(sid,"scene",root=ROOT/"production"/"strict_v1")
            for seed in (17,41):
                panel=SupportPanel(scene,seed,32)
                designs=((1,"hidden"),(2,"hidden"),(2,"known_mass"),(2,"known_joints"),(2,"both"),(2,"all_masses"))
                for repeats,mode in designs:
                    task,identity=panel.make(64,repeats,"hidden" if mode=="all_masses" else mode)
                    if mode=="all_masses":
                        for token,fields in task["inputs"]["load_groups"].items():
                            fields["mass_kg"]={"value":task["targets"]["completion"]["load_groups"][token]["mass_kg"]["value"],"observed_mask":1}
                    mode=f"{mode}_pose_multiplicity_{repeats}"
                    raw=net(task["inputs"])
                    public,flags=certify(task["inputs"],raw,paired=True)
                    assert public["total"] is raw["total"] and public["parts"] is raw["parts"]
                    result={}
                    for family,output in (("raw",raw),("released",public)):
                        labels=[m["mass_kg"]["status"] for m in output["completion"]["load_groups"].values()]
                        result[family]=dict(Counter(labels))
                        acc=counts.setdefault(mode+"_"+family,Counter())
                        acc.update(labels)
                    log.write(json.dumps(dict(scene=sid,seed=seed,mode=mode,support_sha256=identity["support_sha256"],query_sha256=identity["query_sha256"],flags=flags,states=result))+"\n")
    (out/"summary.json").write_text(json.dumps(dict(audit=proof,public_output_counts=counts),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run",required=True,type=Path)
    torch.set_num_threads(1);main(p.parse_args().run)

