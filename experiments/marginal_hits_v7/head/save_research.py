"""Reproduce the strongest trained decision even if the incumbent remains the selected release."""
import json
import shutil
import torch
from extract import HERE,atomic,digest
def main():
    s=json.loads((HERE/'selection.json').read_bytes());name=s['best_fitted'];r=s['candidates'][name]
    loc=HERE/'research_candidate';(loc/'code').mkdir(exist_ok=True,parents=True);code=HERE/('pairwise/code' if r['kind']=='pair' else 'code')
    for p in code.glob('*.py'):shutil.copyfile(p,loc/'code'/p.name)
    ck=torch.load(HERE/'candidates'/(r['tag']+'.pt'),weights_only=True,map_location='cpu')
    ck['state_dict']['enabled_interval']=torch.tensor(True);ck['state_dict']['minimum_expected_gain']=torch.tensor(r['margin'])
    ck['marginal_decision']={'name':name,'role':'best fitted development candidate, independent of whether it beats incumbent'}
    torch.save(ck,loc/'best.pt')
    atomic(loc/'identity.json',{'name':name,'sha256':digest(loc/'best.pt'),'best_fitted':True,'official_choice':s['selected'],'selected_threshold_margin':r['margin'],'development':r['all']})
if __name__=='__main__':main()
