"""After internal release, exercise final model interfaces on technical-group commands before scoring."""
import numpy as np
import torch

from kr300 import HERE,data
from score_external import read,check_lock,portable,validate_inputs,get_net,predictions,atomic,EXTRA_FULL
def main():
    torch.set_num_threads(1);decision=check_lock();db=data();rows=[]
    for w,mode,n in [(1,"local_known",8),(2,"local_masked",16),(1,"local_unlabelled",32),(2,"middle_mass_transfer",64),(2,"workspace_transfer",64)]:
        k=f"w{w}_{mode}_n{n}_s17";it=read(HERE/"tasks.json")[k]
        sup=np.array(it["support_ids"]);ids=np.flatnonzero((db["ws"]==w)&(db["roles"]=="technical"))
        inp=portable().prepare(validate_inputs(db,sup,ids,mode))
        for model in ("parent","candidate",*EXTRA_FULL):
            y,parts=predictions(get_net(model,decision),inp)
            rows.append(dict(method=model,case=k,n=len(y),four_predictions=parts is not None))
    atomic(HERE/"postlock_interface.json",dict(rows=rows,selection_sha256=decision["selection_sha256"]))
if __name__=="__main__":main()
