"""Matched deterministic cross-attention set-regression control, initialized from the same reference."""
import json
from pathlib import Path
import shutil
from hashlib import sha256
STAGE=Path(__file__).resolve().parents[1];ROOT=STAGE.parents[1]
old=ROOT/"runs/strict_standard_set_parts_s17/code"
new=STAGE/"comparison/attention_source_v2"
new.mkdir(parents=True,exist_ok=True)
def immutable(p,content):
    if p.exists() and p.read_bytes()!=content:raise ValueError("Build differs: "+str(p))
    if not p.exists():p.write_bytes(content)
for p in old.glob("*.py"):
    raw=p.read_bytes()
    if p.name=="model.py":
        src=raw.decode()
        line="        self.obs=mlp(107+21,width,width)"
        inject="""        self.cross_key=nn.Linear(width,width,bias=False)
        self.cross_query=nn.Linear(107,width,bias=False)
        self.cross_value=nn.Linear(width,width,bias=False)
        self.cross_out=nn.Linear(width,width,bias=False)
        nn.init.zeros_(self.cross_out.weight)
"""
        if src.count(line)!=1:raise ValueError("Unsupported learned set implementation")
        src=src.replace(line,inject+line)
        start="        conditioned=torch.cat((x[n:],shared.expand(nq,-1),"
        repl="""        cross_context=shared.expand(nq,-1)
        if n:
            logits=(self.cross_query(x[n:]) @ self.cross_key(h).T)/math.sqrt(h.shape[1])
            cross_context=cross_context+self.cross_out(logits.softmax(dim=1) @ self.cross_value(h))
        conditioned=torch.cat((x[n:],cross_context,"""
        if src.count(start)!=1:raise ValueError("Cannot identify the existing conditional query input")
        raw=src.replace(start,repl).encode()
    immutable(new/p.name,raw)
training=(STAGE/"comparison/fullset_training.py").read_text()
needle='("fusion.","local.","selection.","adaptation.","block_prior.","nested_gate.")'
if training.count(needle)!=1:raise ValueError("Unexpected control checkpoint loader")
training=training.replace(needle,'("cross_key.","cross_query.","cross_value.","cross_out.")')
immutable(STAGE/"comparison/train_attention_full.py",training.encode())
print("Independent set-encoder model",sha256((new/"model.py").read_bytes()).hexdigest())

