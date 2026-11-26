from .kr300 import task,block
def validate_inputs(db,sup,ids,mode):
    public=task(db,sup,ids,mode in ("local_unlabelled","local_masked"))
    # Keep exactly the conditions declared for this task, constant across query chunks.
    group=set(x["load_group"] for x in public["support"]+public["query"])
    public["load_groups"]={k:v for k,v in public["load_groups"].items() if k in group}
    if mode=="local_unlabelled":
        public["load_groups"]={"unknown_all":{"mass_kg":block(),"com_flange_mm":block()}}
        for r in public["support"]+public["query"]:r["load_group"]="unknown_all"
    for r in public["query"]:
        if any(x in r for x in ("total_position_error_mm","measured_position_mm","actual_orientation_wxyz","contributions")):raise ValueError("Private query target")
    return public
