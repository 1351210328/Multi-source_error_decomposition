"""Research inference with the v6 load branch and an optional change to the total position prediction."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.source_identification_v6.predict_world import load_predictor
from experiments.source_identification_v6.sentinel_field.universal.predict_public import run

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    d=json.loads(args.input.read_bytes());r=run(load_predictor(),d.get('inputs',d))
    out=json.dumps(r,allow_nan=False,indent=2)+'\n'
    if args.output:
        with args.output.open('x') as f:f.write(out)
    else:sys.stdout.write(out)
if __name__=='__main__':main()

