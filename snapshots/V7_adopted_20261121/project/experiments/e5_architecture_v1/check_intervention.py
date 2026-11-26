"""Check both zeroed context vectors and retained conditioning on observed support."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,sys
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'inference'))
from predict import load_model_class

def test():
    torch.set_num_threads(1)
    ckpath=ROOT/'runs/clean_e5_no_set_context_s29/best.pt'
    ck=torch.load(ckpath,map_location='cpu',weights_only=True)
    net=load_model_class(HERE/'context_off')(**ck['model_kwargs']).eval()
    net.load_state_dict(ck['state_dict'])
    row=json.loads((ROOT/'inference/checks/public_position_only.json').read_bytes())
    widths=net.obs[-1].out_features
    contexts={'hyper':[],'group':[]}
    def check(kind,size):
        def hook(module,args):
            contexts[kind].append(float(args[0][:size].abs().max()))
        return hook
    net.hyper.register_forward_pre_hook(check('hyper',widths))
    net.group.register_forward_pre_hook(check('group',2*widths))
    changed=deepcopy(row)
    for s in changed['support']:s['total_position_error_mm'][0]+=.2
    with torch.no_grad():
        p=net(row);q=net(changed)
    assert all(vals and max(vals)==0 for vals in contexts.values())
    response=float((p['total'][:,:3]-q['total'][:,:3]).abs().max())
    assert response>1e-4
    return dict(checkpoint=hashlib.sha256(ckpath.read_bytes()).hexdigest(),support_records=len(row['support']),
        max_context_to_hyper=0.,max_context_to_group=0.,added_support_x_mm=.2,max_query_position_response_mm=response,
        closed=bool(torch.equal(p['parts'].sum(1),p['total'])),python=sys.executable)
if __name__=='__main__':
    result=test();(HERE/'support_sensitivity_check.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

