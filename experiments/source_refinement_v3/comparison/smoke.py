"""Check every comparator's native input/output and the two trainable controls on development pairs."""
from copy import deepcopy
import os
from pathlib import Path
import torch
from common import evaluate_pair,write,truth
from methods import STAGE,CATALOG,instantiate
from schedule import cases,read_pair,episode_id
from train_controls import covariance_loss
from pairs.dataset import list_pairs
from losses import objective
def main():
    torch.manual_seed(364);torch.set_num_threads(1)
    vs=list_pairs("development",ready_only=True);assert vs
    check=next(x for x in cases(vs[:1],397) if x["profile"]=="mixed" and x["n_support"]==16)
    task=read_pair(check);assert episode_id(check)==task["episode_id"]
    public=[task[side]["inputs"] for side in ("a","b")]
    for x in public:
        assert all("total_position_error_mm" not in r and "contributions" not in r for r in x["query"])
    result={}
    for key,info in CATALOG.items():
        net=instantiate(key)
        with torch.inference_mode():
            a,b=[net(x) for x in public]
            z=evaluate_pair(task["a"],task["b"],a,b,info.sources)
            result[key]={"total_position_mm":z["position_mm"],"supported_sources":list(z["sources"])}
        if key in ("parent","set_parts"):
            net.train();net.zero_grad()
            a,b=[net(x) for x in public]
            loss=.25*(objective(task["a"],a,2.,.1)+objective(task["b"],b,2.,.1))+4*covariance_loss(task,a,b)
            loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True))
            assert norm>0;result[key]["actual_grad_norm"]=norm
    write(STAGE/"comparison/checks/development_interfaces.json",{"episode_id":task["episode_id"],"outcomes":result})
    print(result)
if __name__=="__main__":main()

