"""Predict world-frame source contributions with the locked bounded-field support model."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from inference.predict import FrozenScenePredictor
from experiments.world_sources_v4.predict_world import predict
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_predictor():
    b=HERE/'bounded_field/release';lock=json.loads((b/'lock.json').read_bytes())
    if digest(b/'best.pt')!=lock['checkpoint_sha256']:raise ValueError('Changed checkpoint')
    if any(digest(b/'code'/name)!=val for name,val in lock['files'].items()):raise ValueError('Changed inference implementation')
    return FrozenScenePredictor(b/'best.pt',b/'code')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path);a=p.parse_args()
    torch.set_num_threads(2);doc=json.loads(a.input.read_bytes());out=predict(load_predictor(),doc.get('inputs',doc));text=json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if a.output:
        with a.output.open('x') as f:f.write(text)
    else:sys.stdout.write(text)
if __name__=='__main__':main()

