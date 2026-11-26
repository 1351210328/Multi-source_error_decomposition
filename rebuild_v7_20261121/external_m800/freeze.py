"""Freeze external evaluation software and its preregistered inputs before main completion."""
from evidence import H,R,sha,load,write
from pathlib import Path
import ast,sys

def main():
    files=[p for s in ('*.py','*.sh','qualification/*.py','native/*.py') for p in H.glob(s)]
    files += [H/p for p in ('DESIGN.json','plan.jsonl','native/registry.json','upstream.json','logs/collision_precheck.log','logs/usd_precheck.log')]
    for f in files:
        if f.suffix=='.py':ast.parse(f.read_text())
    expected={p.relative_to(H).as_posix():sha(p) for p in sorted(files)}
    target=H/'SOFTWARE_LOCK.json'
    if target.exists() and load(target)!=expected:raise ValueError('External method already registered with different contents')
    if not target.exists():
        if any((R/f).exists() for f in ('training/COMPLETE.json','studies/receipt.json')):raise ValueError('Cannot preregister retroactively')
        write(target,expected)
    print('Frozen',len(expected),'files',sha(target),flush=True)
if __name__=='__main__':main()
