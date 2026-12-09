"""Run historical and candidate suites in their documented import contexts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SUITES=[(ROOT.parent/"geu_v5", ["-m","unittest","discover","-s","tests","-v"]),
        (ROOT.parent/"geu_v5_2", ["-m","unittest","discover","-s",".","-p","test_v52.py","-v"]),
        (ROOT,["-m","unittest","discover","-s",".","-v"])]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    args=p.parse_args()
    failed=False
    with args.output.open("w",encoding="utf8") as output:
        for folder,command in SUITES:
            r=subprocess.run([sys.executable,*command],cwd=folder,stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,env={**os.environ,"PYTHONIOENCODING":"utf-8","OPENBLAS_NUM_THREADS":"2"})
            print(folder.name," ".join(command),"exit",r.returncode,file=output)
            output.write(r.stdout.decode("utf-8",errors="replace")+"\n")
            failed|=bool(r.returncode)
    sys.exit(int(failed))

