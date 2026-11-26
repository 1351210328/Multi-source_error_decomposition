"""Check signed-by-digest V8 parameters and source files against their preregistration."""
from . import data
def main():
    h=data.T/'training_protocol.json';protocol=data.read(h)
    for name,sig in protocol['software_files'].items():
        if data.sha(data.R/name)!=sig:
            raise ValueError('Preregistered source changed: '+name)
    if data.PLAN_SHA!=protocol['plan_sha256'] or data.sha(data.G/'plan.jsonl')!=data.PLAN_SHA:
        raise ValueError('Corpus differs from preregistration')
    if protocol['legacy_weight_paths'] or protocol['legacy_prior_paths']:
        raise ValueError('Old training artefact forbidden')
    print('Verified V8 preregistration',data.sha(h),flush=True)
if __name__=='__main__':main()
