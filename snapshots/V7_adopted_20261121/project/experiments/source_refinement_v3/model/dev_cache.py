"""Materialize common frozen calibration-free development seed, without touching other cache jobs."""
import concurrent.futures
from pathlib import Path
import time
import json
import sys
from cache import init,collect
from tools_model import STAGE,HERE,atomic,digest
from pairs.dataset import list_pairs

def main():
    out=HERE/"formal_cache";rec=out/"shared_dev397.json";seed=397
    with concurrent.futures.ProcessPoolExecutor(max_workers=5,initializer=init) as pool:
        while True:
            total=list_pairs("development",ready_only=False);available=list_pairs("development",ready_only=True)
            jobs=[(v,seed,str(out),False) for v in available if not (out/f"development_{seed}_{v['parent']}_{v['variant']}.pt").exists()]
            if jobs:print("cached",sum(pool.map(collect,jobs)),flush=True)
            if len(total)==len(available):break
            time.sleep(12)
    atomic(rec,{"seed":seed,"pairs":len(total),"episodes":12*len(total),"implementation":digest(Path(__file__))})
if __name__=="__main__":main()
