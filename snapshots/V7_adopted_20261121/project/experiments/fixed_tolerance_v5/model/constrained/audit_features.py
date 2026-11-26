"""Fixed-weight development ablation; may neither enter model selection nor access test or calibration."""
import importlib.util
import json
import sys
from pathlib import Path
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
spec=importlib.util.spec_from_file_location('locked_constrained_fit',here/'fit.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);f=c.f

@torch.inference_mode()
def main():
    s=json.loads((here/'selection.json').read_bytes())
    if f.digest(here/'best.pt')!=s['checkpoint_sha256']:raise RuntimeError('Model differs from locked weights')
    ck=torch.load(here/'best.pt',weights_only=True,map_location='cpu')
    m=f.load_model_class(here/'code')(**ck['model_kwargs']);m.load_state_dict(ck['state_dict'])
    device=torch.device('cuda:0');m.fixed_head.to(device).eval()
    data,bounds=f.load('development',device)
    tau=torch.tensor(s['thresholds'],device=device).repeat_interleave(3).reshape(1,1,6)
    rec={}
    for name,cols in [('complete',()),('omit_posterior_field_discrepancy',(0,)),('omit_support_mechanical_fit',(1,)),('omit_both_posterior_directions',(0,1))]:
        # Copy and mask only the two queried vector features. Public context and other directions stay identical.
        pred=torch.empty_like(data['err']);n=len(pred)
        for l in range(0,n,f.BS):
            a=slice(l,min(l+f.BS,n));bank=data['bank'][a].clone()
            for col in cols:bank[:,:,:,col]=0
            pred[a]=m.fixed_head(bank,data['ctx'][a])
        em=c.with_gains(data,pred,bounds,m.position_gains.tolist(),bool(m.install_anchor_v4))
        rec[name]=f.evaluator(em,bounds,tau,None,1);del pred,em
    f.atomic(here/'feature_ablation.json',{'qualifier':'frozen head and gains on development only; removal without retraining and after selection; contrasts are conditional on this trained model','weights':s['checkpoint_sha256'],'sets':rec})
if __name__=='__main__':main()
