"""Research prediction for complete mechanical input. Uses public measurements only."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.source_identification_v6.sentinel.mechanics import predict as known_mechanics
from experiments.source_identification_v6.sentinel_field.field import fit_predict
from experiments.world_sources_v4.predict_world import world_inputs
from inference.predict import prepare

SOURCES=("installation","joint","payload","unknown")


def features(rows, scene, groups):
    robot=scene["robot_nominal"]
    pos=np.asarray([r["target_pose"]["position_mm"] for r in rows],float)/robot["reach_reference_mm"]
    qr=np.asarray([r["target_pose"]["orientation_wxyz"] for r in rows],float)
    m=np.array([groups[r["load_group"]]["mass_kg"]["value"]/robot["rated_payload_kg"] for r in rows])
    return pos,qr,m


def predict_public(public):
    data=prepare(world_inputs(public))
    scene=data["scene"];groups=data["load_groups"];support=data["support"];query=data["query"]
    phys_s=known_mechanics(dict(data,query=support))[0]
    phys_q=known_mechanics(data)[0]
    residual=np.array([r["total_position_error_mm"] for r in support])-phys_s[:,:,:3].sum(1)
    sp,sr,sm=features(support,scene,groups);qp,qr,qm=features(query,scene,groups)
    unknown=fit_predict(scene,sp,sr,sm,residual,qp,qr,qm)
    parts=np.concatenate((phys_q,np.column_stack((unknown,np.zeros_like(unknown)))[:,None]),axis=1)
    def pack(v):return {"position_mean_mm":v[:3].tolist(),"orientation_rotvec_deg":v[3:].tolist()}
    return {"output_frame":"world","query":[{"query_index":i,"load_group":r["load_group"],
            "total":pack(parts[i].sum(0)), "contributions":{name:pack(parts[i,j]) for j,name in enumerate(SOURCES)}}
            for i,r in enumerate(query)]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--input",type=Path,required=True);cli.add_argument("--output",type=Path)
    args=cli.parse_args();doc=json.loads(args.input.read_bytes())
    result=predict_public(doc.get("inputs",doc));blob=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x") as f:f.write(blob)
    else:sys.stdout.write(blob)
