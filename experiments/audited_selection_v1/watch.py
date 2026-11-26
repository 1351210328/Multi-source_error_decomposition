"""Score registered broad candidates as their training finishes, without opening any test label."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
GROUPS={"strict_growth_1200":{"v009":[17,29,41,53,67],"v011":[17],"v012":[17,29,41]},
        "strict_growth_2500":{"v009":[17,41],"v012":[17,41]},
        "strict_standard":{"v009":[17,29,41,53,67],"v012":[17,29,41,53,67]}}


def score(name):
    with (ROOT/"logs"/(name+"_comparison.log")).open("x") as log:
        subprocess.run([sys.executable,"-u",str(HERE/"panel.py"),"--run",name],cwd=ROOT,
                       stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    todo={f"{stage}_{model}_s{s}" for stage,ms in GROUPS.items() for model,seeds in ms.items() for s in seeds}
    todo.add("strict2_v008_broad_s17");live={};results={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        while todo or live:
            for name,future in list(live.items()):
                if future.done():
                    try:future.result();results[name]="complete"
                    except Exception as exc:results[name]=repr(exc)
                    del live[name]
                    (HERE/"journal.json").write_text(json.dumps(results,indent=2)+"\n")
            for name in sorted(todo):
                if len(live)>=4:break
                if (ROOT/"runs"/name/"finished.json").is_file():
                    live[name]=pool.submit(score,name);todo.remove(name)
            if todo or live:time.sleep(15)

