"""Run the fixed-tolerance estimator on nominal and measured workcell-world coordinates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4 import predict_world as world

def load_predictor():
    record=json.loads((HERE/'evaluation/lock.json').read_bytes())
    checkpoint=Path(record['checkpoint'])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=record['checksums'][str(checkpoint)]:
        raise ValueError('Checkpoint differs from locked development selection')
    for path in Path(record['code_dir']).glob('*.py'):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record['checksums'][str(path.resolve())]:
            raise ValueError('Inference code differs from the checked release')
    return world.interface.FrozenScenePredictor(checkpoint,Path(record['code_dir']))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path)
    a=parser.parse_args();torch.set_num_threads(2)
    doc=json.loads(a.input.read_bytes())
    result=world.predict(load_predictor(),doc.get('inputs',doc))
    text=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if a.output:
        with a.output.open('x') as f:f.write(text)
    else:sys.stdout.write(text)
if __name__=='__main__':main()

