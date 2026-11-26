"""Frozen-selected original-label developer set verification, not another selection step."""
import json
import numpy as np
import torch
from extract import HERE,atomic,digest,load_model_class
from train import combine,TOL
def main():
    s=json.loads((HERE/'selection.json').read_bytes());p=HERE/s['selected_checkpoint']
    if digest(p)!=s['checkpoint_sha256']:raise ValueError('Wrong release')
    if not (HERE/'exact_targets_complete.json').is_file():raise RuntimeError('Missing full-precision labels')
    ck=torch.load(p,weights_only=True,map_location='cpu');m=load_model_class(HERE/s['selected_code'])(**ck['model_kwargs'])
    m.load_state_dict(ck['state_dict']);m=m.eval().to('cuda:0')
    from save_research import main as save_best_fitted
    save_best_fitted()
    loc=HERE/'research_candidate';extra=torch.load(loc/'best.pt',weights_only=True,map_location='cpu')
    model2=load_model_class(loc/'code')(**extra['model_kwargs']);model2.load_state_dict(extra['state_dict']);model2=model2.eval().to('cuda:0')
    rc=s['candidates'][s['best_fitted']]
    rows=[[],[],[]];maxlabel=0.;knownmax=0.;closure=0.;action_axes=0;checked=0
    with torch.inference_mode():
        for file in sorted((HERE/'cache/development').glob('*.npz')):
            with np.load(file,allow_pickle=False) as f:
                x,b,h,mask=(torch.from_numpy(f[k]).cuda() for k in ('x','base','hint','mask'))
                sid=str(f['scene']);n=int(f['budget']);pr=str(f['profile']);target=f['target']
            with np.load(HERE/'exact_targets'/(sid+'.npz'),allow_pickle=False) as g:y=g['position']
            maxlabel=max(maxlabel,float(np.max(np.abs((y-b.double().cpu().numpy())-target))))
            if maxlabel>1e-4:raise ValueError('Query order or raw label mismatch')
            if s['selected']=='incumbent':step=torch.zeros_like(b)
            elif s['selected_metrics']['kind']=='pair':step=m.pair_head.choose(x,b,h,mask,m.minimum_expected_gain)
            else:step=m.interval_head.decide(x,b,h,mask,m.minimum_expected_gain)
            d=torch.cat((step[:,:3],-step[:,:3].sum(1,keepdim=True)),1);new=b+d;actual_change=new.double()-b.double()
            closure=max(closure,float(actual_change.sum(1).abs().max()))
            knownmax=max(knownmax,float(torch.where(mask,0,actual_change).abs().max()))
            action_axes+=int((actual_change.abs().max(1).values>0).sum());checked+=len(b)
            if s['selected']==s['best_fitted']:newresearch=new
            else:
                alt=(model2.pair_head.choose if rc['kind']=='pair' else model2.interval_head.decide)(x,b,h,mask,model2.minimum_expected_gain)
                alt=torch.cat((alt[:,:3],-alt[:,:3].sum(1,keepdim=True)),1);newresearch=b+alt
                newchange=newresearch.double()-b.double()
                knownmax=max(knownmax,float(torch.where(mask,0,newchange).abs().max()));closure=max(closure,float(newchange.sum(1).abs().max()))
            for j,pred in enumerate((b,new,newresearch)):
                err=pred.double().cpu().numpy()-y;hit=np.abs(err)<=TOL
                rows[j].append({'budget':n,'profile':pr,'n':len(b),'hits':hit.sum(0).tolist(),'sse':np.square(err).sum(0).tolist(),
                    'joint':hit.all(1).sum(0).tolist(),'whole':int(hit.all(1).all(1).sum())})
    if knownmax!=0 or closure>5e-5:raise ArithmeticError('Known component or conservation failed')
    a,bb,research=[combine(r) for r in rows];atomic(HERE/'exact_development.json',{'checkpoint_sha256':s['checkpoint_sha256'],
      'archived_float64_source_raw_targets':True,'unchanged_known_source_coordinates_max_abs':knownmax,'source_change_closure_roundoff':closure,
      'cache_max_residual_label_approximation_mm':maxlabel,'changed_query_axes':action_axes,'checked_query_budget_pairs':checked,
      'incumbent':a,'selected':bb,'best_fitted':research,'best_fitted_sha256':digest(loc/'best.pt'),'exact_70pct_reached_on_development':100*bb['all']['hits']>=70*bb['all']['trials']})
    print(bb['all'],flush=True)
if __name__=='__main__':main()
