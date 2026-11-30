"""Resolve generation assets from their pinned FK representative only."""
import csv
from hashlib import sha256
import json

from asset_catalog import read_snapshot

FROZEN_SPLIT_SHA256 = "50cddb8cc235ad47c026f0ea74da97e26bdeb9dca92a47dbd5828a64690d3821"


def frozen_manifest(data):
    if sha256(data).hexdigest() != FROZEN_SPLIT_SHA256:
        raise ValueError("The v5 split manifest differs from its pinned SHA-256")
    manifest = json.loads(data)
    if len(manifest["models"]) != 79 or len({m["structure"] for m in manifest["models"]}) != 71:
        raise ValueError("Unexpected representative counts")
    return manifest


def load_representatives(split, snapshot):
    manifest = frozen_manifest(split.read_bytes())
    models = {m["path"]:m for m in read_snapshot(snapshot)["models"]}
    entries = []
    for group in manifest["models"]:
        model = models[group["path"]]
        if model["audit"]["closed"] or model["label"] != group["model"]:
            raise ValueError("Representative does not match its frozen definition")
        entries.append((group,model))
    return entries


def audit_mapping(entries, asset_csv, output):
    lookup = {member:group for group,_ in entries for member in group["all_members"]}
    with asset_csv.open(encoding="utf-8-sig", newline="") as f:
        original = list(csv.DictReader(f))
    rows = []
    for row in original:
        path = row["usd_path"]
        group = lookup.get(path)
        chosen = bool(group and group["path"] == path)
        decision = "representative" if chosen else "alias_audit_only" if group else "excluded_passive_loop"
        reason = ("physical evidence pending" if chosen else "identical nominal FK" if group
                  else "passive-loop arm topology")
        rows.append({"source_model":row["model"],"source_asset":path,"asset_sha256":row["source_sha256"],
                     "decision":decision,"reason":reason,"nominal_fk":group["signature"] if group else "",
                     "structure":group["structure"] if group else "",
                     "representative_model":group["model"] if group else "",
                     "representative_asset":group["path"] if group else "",
                     "partition":group["partition"] if group else "",
                     "planned_installations":200 if chosen else 0,"production_eligible":False})
    from collections import Counter
    assert Counter(x["decision"] for x in rows)=={
        "representative":79,"alias_audit_only":17,"excluded_passive_loop":13}
    with output.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

