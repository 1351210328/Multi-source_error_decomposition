"""Physics profiles inherit the immutable FK signature and partition."""
from hashlib import sha256
import json


def canonical_digest(item):
    return sha256(json.dumps(item,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def allocate(model, profiles):
    """Balance evidence-qualified configurations within each existing role."""
    choices=[p for p in profiles if p["production_eligible"] is True]
    if not choices:
        return {}
    ids=[p["physical_profile_id"] for p in choices]
    if len(set(ids)) != len(ids):
        raise ValueError("Identical eligible profiles must share one ID")
    for p in choices:
        if (p["kinematic_model_id"]!=model["signature"] or p["structural_cluster_id"]!=model["structure"]
                or p["partition"]!=model["partition"]):
            raise ValueError("Physical profile attempts to change kinematic partition")
    out={}
    for role, slots in model["installations_by_role"].items():
        if len(slots)<len(ids):
            raise ValueError("Existing role cannot cover the approved configurations")
        ordered=sorted(slots,key=lambda i:canonical_digest([model["signature"],"v5.1-profile-slot",role,i]))
        ranked=sorted(ids,key=lambda i:canonical_digest([model["signature"],"v5.1-profile-order",role,i]))
        out.update((index,ranked[n%len(ranked)]) for n,index in enumerate(ordered))
    if len(out)!=200:
        raise ValueError("Profile allocation cannot change an FK model's installation quota")
    return out

