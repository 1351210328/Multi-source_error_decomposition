"""Lock the highest all-source, all-position-coordinate development hit rate before any new holdout score."""
import json
import shutil
from pathlib import Path
import numpy as np
import torch
from extract import HERE,BASE,load_model_class,atomic,digest
def main():
    methods={};baseline=None
    for kind in ('mixture','pair'):
        for seed in (401,1301):
            r=json.loads((HERE/'candidates'/f'{kind}_{seed}_finished.json').read_bytes())
            if r['plan']!=digest(HERE/'design.json') or r['complete_epochs']!=16:raise ValueError('Incomplete or mismatched family')
            methods.update(r['methods'])
            if baseline is None:baseline=r['baseline']
            elif baseline['all']['hits']!=r['baseline']['all']['hits']:raise ValueError('Incumbent differs across runs')
    if len(methods)!=36:raise ValueError('Incorrect number of candidates')
    best=min(methods,key=lambda k:(-methods[k]['all']['hits'],np.mean(methods[k]['all']['source_vector_rms']),k))
    chosen=best if methods[best]['all']['hits']>baseline['all']['hits'] else 'incumbent'
    r=methods[best];code=HERE/('pairwise/code' if r['kind']=='pair' else 'code')
    if chosen=='incumbent':code=BASE.parent/'code'
    release=HERE/'release';(release/'code').mkdir(parents=True,exist_ok=True)
    for f in code.glob('*.py'):shutil.copyfile(f,release/'code'/f.name)
    ck=torch.load(HERE/'candidates'/(r['tag']+'.pt'),weights_only=True,map_location='cpu')
    ck['state_dict']['minimum_expected_gain']=torch.tensor(r['margin'])
    ck['state_dict']['enabled_interval']=torch.tensor(chosen!='incumbent')
    ck['marginal_decision']={'name':chosen,'primary_target':.70,'tolerance_mm':.158004,'development_hits':(methods[best] if chosen==best else baseline)['all']['hits']}
    if chosen=='incumbent':
        shutil.copyfile(BASE,release/'best.pt')
        ck=torch.load(BASE,weights_only=True,map_location='cpu')
    else:torch.save(ck,release/'best.pt')
    test=load_model_class(release/'code')(**ck['model_kwargs']);test.load_state_dict(ck['state_dict'],strict=True)
    result={'objective':'pool four sources x world XYZ x six support budgets; estimated residual-coordinate proportion at most ±0.158004 mm; target 70 percent',
         'selected':chosen,'best_fitted':best,'selected_code':'release/code','selected_checkpoint':'release/best.pt','checkpoint_sha256':digest(release/'best.pt'),
         'incumbent_sha256':digest(BASE),'training_installations':3013,'training_rows_per_epoch':6024995,'all_epochs':16,
         'development_installations':433,'distinct_development_records':865685,'development_query_budget_pairs':5194110,'design_sha256':digest(HERE/'design.json'),
         'incumbent':baseline,'selected_metrics':methods[chosen] if chosen in methods else baseline,'candidates':methods,
         'label_precision':'development sweep uses simulator target minus original prediction cast to float32 for caching and exact deployed correction float32 arithmetic. Raw float64-label direct verification must be cited when exact integer counts are needed.',
         'trained_modules':['two conditional mixture heads','two constrained pair-action expected-hit heads'],'parent_total_and_source_angles':'frozen by architecture','releases_unchanged':True}
    atomic(HERE/'selection.json',result);print(chosen,result['selected_metrics']['all'],flush=True)
if __name__=='__main__':main()
