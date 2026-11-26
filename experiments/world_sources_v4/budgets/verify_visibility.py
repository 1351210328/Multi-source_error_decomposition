"""Verify optional measured orientations, mandatory nominal kinematics, and shared masks on redrawn supports."""
import json
from pathlib import Path
from collections import Counter
from world_budget import BUDGETS, LAYOUTS, HERE, episodes, open_world

def main():
    reg=json.loads((HERE/"frozen_development/protocol.json").read_bytes())
    counts=Counter()
    for sid in reg["ids"]:
        scene=open_world(sid,expected_split="development")
        for profile in reg["profiles"]:
            columns={}
            for mode in LAYOUTS:
                for seed in reg["support_seeds"]:
                    for n in BUDGETS:
                        for fold,ep in enumerate(episodes(scene,n,reg["partition_seed"],profile,mode,support_seed=seed)):
                            ctx=ep.context()["inputs"]
                            def equal(key,obj):
                                s=json.dumps(obj,sort_keys=True,separators=(",",":"))
                                assert columns.setdefault((fold,key),s)==s
                            equal("load",ctx["load_groups"])
                            equal("scene",ctx["scene"])
                            qr=ep.query_rows[:reg["query_rows_per_fold"]]
                            equal("query_rows",qr.tolist())
                            pub,_,_=ep.numeric(qr)
                            equal("nominal",list(zip(pub["command_joint_deg"].tolist(),pub["target_position_mm"].tolist(),pub["target_orientation_wxyz"].tolist(),pub["load_group"])))
                            for i,x in zip(ep.support_rows,ctx["support"]):
                                equal(int(i),x)
                                assert len(x["command_joint_deg"])==6 and len(x["target_pose"]["position_mm"])==3
                                assert len(x["target_pose"]["orientation_wxyz"])==4 and len(x["total_position_error_mm"])==3
                                o=x["actual_orientation_wxyz"]
                                assert (o["value"] is None)==(o["observed_mask"]==0)
                                if profile=="position_only":assert o=={"value":None,"observed_mask":0}
                                if profile=="full":assert o["observed_mask"]==1
                                counts[f"{profile}/{o['observed_mask']}"]+=1
                            counts["episodes"]+=1
    result=dict(independent_installations=len(reg["ids"]),all_masks_match_across_redraws_budgets_and_layouts=True,occurrences_with_repeated_rows=counts,query_rows_per_fold=reg["query_rows_per_fold"])
    (HERE/"visibility_receipt.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)

if __name__=="__main__":main()

