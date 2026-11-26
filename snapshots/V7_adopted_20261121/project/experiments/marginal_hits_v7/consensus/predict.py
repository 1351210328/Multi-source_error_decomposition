"""Load or invoke a named marginal-hit candidate with the project's normal public protocol."""
from pathlib import Path
import argparse,json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from inference.predict import FrozenScenePredictor

def predictor(family='interval',candidate='selected'):
    if family not in ('interval','policy'):raise ValueError('Unknown family')
    p=HERE if family=='interval' else HERE/'policy'
    reg=json.loads((p/'development_selection.json').read_bytes())
    ck=p/'best.pt' if candidate=='selected' else Path(reg['candidate_files'][candidate]['checkpoint'])
    return FrozenScenePredictor(ck,p/'code')
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--input',type=Path,required=True);cli.add_argument('--family',choices=['interval','policy'],default='interval')
    cli.add_argument('--candidate',default='selected');cli.add_argument('--output',type=Path);args=cli.parse_args()
    doc=json.loads(args.input.read_bytes());pred=predictor(args.family,args.candidate).predict(doc.get('inputs',doc))
    s=json.dumps(pred,ensure_ascii=False,allow_nan=False,indent=2)
    if args.output is None:print(s)
    else:
        with args.output.open('x') as f:f.write(s+'\n')

