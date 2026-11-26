"""Byte-hash the frozen population data actually used by both runtime input paths; no labels are decoded."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, file_digest
import json
from pathlib import Path
import time
from full_coverage import MANIFEST_SHA256,ROOT,_manifest,require


def inspect(item):
    fid,entry=item
    refs=entry["digests"]
    files={"raw":ROOT/"data"/(fid+".csv"),"physical_receipt":ROOT/"receipts"/(fid+".json"),"scenes":ROOT/"scenes"/(fid+".json"),
           "fast_cache":ROOT/"fast_cache"/(fid+".json"),"cache_npz":ROOT/"fast_cache"/(fid+".npz"),
           "base_views_v2":ROOT/"base_views_v2"/(fid+".json"),"base_npz":ROOT/"base_views_v2"/(fid+".npz")}
    fingerprint=sha256()
    counted=0
    for field,path in files.items():
        with path.open("rb") as stream:
            observed=file_digest(stream,"sha256").hexdigest()
        require(refs[field]==observed,"Frozen input differs: "+str(path))
        fingerprint.update((field+":"+observed).encode())
        counted+=path.stat().st_size
    return entry["splits"]["seen_model_scene_holdout"],fid,counted,fingerprint.hexdigest()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"selfcheck/frozen_input_bytes.json")
    args=p.parse_args()
    now=time.monotonic()
    parts=collections.defaultdict(sha256)
    tot=collections.Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for split,fid,n,fingerprint in pool.map(inspect,sorted(_manifest().items())):
            tot["installations"]+=1
            tot["bytes"]+=n
            tot["files"]+=7
            parts[split].update((fid+fingerprint).encode())
    out=dict(passed=True,source_manifest_sha256=MANIFEST_SHA256,counts=tot,sha256_by_partition={s:h.hexdigest() for s,h in parts.items()},
             scope="raw source CSV, native receipt, scene configuration, fast cache binary and receipt, actual-base binary and receipt",
             evaluated_test_predictions=False,decoded_test_labels=False,seconds=time.monotonic()-now)
    args.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)
