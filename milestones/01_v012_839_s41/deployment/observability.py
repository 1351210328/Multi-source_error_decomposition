"""Conservative public completion certificate derived from exact static-mechanics symmetries."""
from collections import defaultdict
import json


def ordered_inputs(inputs):
    """Canonical public order for reproducible finite-precision set reductions."""
    def key(row):
        return (tuple(row["command_joint_deg"]),row["load_group"],
                json.dumps(row,sort_keys=True,allow_nan=False,separators=(",",":")))
    return dict(inputs,support=sorted(inputs["support"],key=key))



def components(field, size):
    value, mask = field["value"], field["observed_mask"]
    values = value if isinstance(value, list) else [value]*size
    flags = mask if isinstance(mask, list) else [mask]*size
    return [float(x) if flag else None for x,flag in zip(values, flags)]


def pose_components(support):
    """Connected load groups linked by an exact (modulo one turn) shared commanded pose."""
    cells = defaultdict(set)
    for row in support:
        q = tuple((float(x)+180.)%360.-180. for x in row["command_joint_deg"])
        cells[q].add(row["load_group"])
    adjacent = defaultdict(set)
    for group in cells.values():
        if len(group) > 1:
            for token in group:
                adjacent[token].update(group)
    remaining = set(adjacent)
    while remaining:
        group = set()
        pending = {remaining.pop()}
        while pending:
            token = pending.pop()
            group.add(token)
            pending.update(adjacent[token]-group)
        remaining.difference_update(group)
        yield group


def remove_unidentified(field, indices, size):
    """Preserve observations, original mask, and the private working estimate."""
    states = field["status"]
    states = list(states) if isinstance(states,list) else [states]*size
    changed = {j for j in indices if states[j]=="imputed"}
    if not changed:
        return field
    for j in changed:
        states[j]="unresolved"
    value=field["completed_value"]
    if all(s=="unresolved" for s in states):
        value=None
    else:
        value=[v if s!="unresolved" else None for v,s in zip(value,states)]
    scalar_status = not isinstance(field["observed_mask"],list) and len(set(states))==1
    return dict(field,completed_value=value,status=states[0] if scalar_status else states)


def certify(inputs, pred, *, paired):
    """Restrict published absolute parameter claims without changing four sources or total predictions."""
    fields = inputs["load_groups"]
    support = inputs["support"]
    active = {r["load_group"] for r in support}
    mass = {t:components(v["mass_kg"],1)[0] for t,v in fields.items()}
    compliance = components(inputs["scene"]["joint_compliance_rad_per_nm"],6)
    scale_free = not any(mass[t] is not None and mass[t]>0 for t in active) and not any(
        c is not None and c>0 for c in compliance)
    rejected = {t for t,m in mass.items() if scale_free and m is None}
    additive=[]
    if paired:
        for group in pose_components(support):
            if any(mass[t] is not None for t in group):
                continue
            com=[components(fields[t]["com_flange_mm"],3) for t in group]
            # A common first-moment increment remains feasible when the public
            # COM constraints on each component admit a common value.
            compatible=True
            for j in range(3):
                known = [v[j] for v in com if v[j] is not None]
                if known and max(known)-min(known)>1e-7:
                    compatible=False
                    break
            if compatible:
                rejected.update(group)
                additive.append(sorted(group))
    old=pred["completion"]
    scene=dict(old["scene"])
    if scale_free:
        key="joint_compliance_rad_per_nm"
        scene[key]=remove_unidentified(scene[key],range(6),6)
    loads=dict(old["load_groups"])
    for token in rejected:
        loads[token]=dict(loads[token],mass_kg=remove_unidentified(loads[token]["mass_kg"],[0],1))
    return dict(pred,completion={"scene":scene,"load_groups":loads}), {
        "unanchored_mass_compliance_scale":scale_free,"unanchored_mass_contrast_components":additive}

