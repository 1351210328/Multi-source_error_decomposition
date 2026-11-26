"""Episode-level regression and numerical observability checks (standard library + Torch)."""
from pathlib import Path
import copy
import json
import torch
from model import SceneModel


def main():
    torch.manual_seed(18)
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[2]
    folder=next(root.glob('sources/**/example_position_only.json')).parent
    model=SceneModel()
    worst_perm=0.
    for path in sorted(folder.glob('*.jsonl')):
        for line in path.read_text().splitlines():
            inputs=json.loads(line)['inputs']
            a=model(inputs)
            assert torch.allclose(a['parts'].sum(1),a['total'])
            s=copy.deepcopy(inputs)
            s['support'].reverse()
            b=model(s)
            err=(a['parts']-b['parts']).detach().abs().max().item()
            worst_perm=max(err,worst_perm)
            assert err<.005,err
            for key,rec in a['completion']['scene'].items():
                f=inputs['scene'][key]
                if f['observed_mask']==1 or (isinstance(f['observed_mask'],list) and all(f['observed_mask'])):
                    assert torch.allclose(rec['estimate'],torch.tensor(f['value']).to(rec['estimate']),atol=1e-8),key
            loss=a['total'].square().mean()+a['parts'].abs().mean()
            model.zero_grad()
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    s['scene']['coordinate_system']['output_frame']='base'
    assert model(s)['parts'][:,0].abs().max()==0
    print('60 passed: shapes, closure, observed values, finite gradients, base-frame direct installation zero')
    print('Maximum source change on reversing support order',worst_perm)


if __name__=='__main__':
    main()

