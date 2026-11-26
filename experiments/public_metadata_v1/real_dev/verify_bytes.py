"""Check the serialized floating-point bit patterns, including signed zero, using the same 60 development inputs."""
from pathlib import Path
import json
import torch
import verify_real

def main():
    torch.set_num_threads(2)
    reference=torch.equal
    calls=0
    def equal(a,b):
        nonlocal calls
        calls+=1
        return reference(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    tasks,_=verify_real.create_inputs()
    results={}
    original=json.loads((verify_real.HERE/'identity.json').read_text())
    torch.equal=equal
    try:
        for name in verify_real.RUNS:
            checks=verify_real.verify(name,tasks)
            assert checks['overlay']==original['runs'][name]['overlay']
            assert checks['cells']==original['runs'][name]['cells']
            results[name]=len(checks['cells'])
    finally:
        torch.equal=reference
    report=dict(comparison='contiguous floating tensor reinterpreted as uint8, including signed zero',
                cases=results,successful_tensors=calls,reference_sha256=verify_real.digest(verify_real.HERE/'identity.json'))
    assert calls>=len(tasks)*len(results)*5
    target=verify_real.HERE/'byte_identity.json'
    target.write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':
    main()
