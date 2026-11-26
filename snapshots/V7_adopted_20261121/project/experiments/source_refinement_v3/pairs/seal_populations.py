"""Seal an explicit accepted/rejected row for every registered intervention in each split."""
import time
from dataset import HERE,NATIVE,read,digest,tables
from audit_data import atomic,FRESH
def main():
    parents,variants=tables()
    roles=['train','development','blind']
    while roles:
        for role in roles[:]:
            seal=HERE/'audit'/('closed_'+role+'.json')
            if not seal.exists():continue
            s=read(seal);ids=set(s['accepted_ids']);rows=[]
            for key,v in variants.items():
                if v['role']!=role:continue
                pid=v['paired_parent_id'];item=dict(parent=pid,variant=key,role=role,model=v['model_key'],brand=v['brand'],mechanism=v['mechanism'],strength=v['strength'])
                if key in ids:
                    item.update(status='accepted',source_receipt_sha256=digest(NATIVE/'receipts'/(key+'.json')),audit_sha256=s['individual_audit_sha256'][key])
                elif key in s['rejected_interventions']:
                    item.update(status='rejected',reason=s['rejected_interventions'][key],rejection_sha256=digest(NATIVE/'errors'/(key+'.json')))
                else:
                    assert key in s['rejected_parent_variant_ids']
                    p=FRESH/'errors'/(pid+'.json');item.update(status='rejected_parent',reason=read(p)['error'],rejection_sha256=digest(p))
                rows.append(item)
            assert len(rows)==s['planned'] and len(ids)==sum(r['status']=='accepted' for r in rows)
            rec=dict(role=role,intended_count=s['planned'],accepted_ids=sorted(ids),parents=sorted({r['parent'] for r in rows}),models=sorted({r['model'] for r in rows}),
                     entries=rows,source_audit_sha256=digest(seal),design_sha256=s['design_sha256'])
            path=HERE/('population_'+role+'.json')
            if path.exists():assert read(path)==rec
            else:atomic(path,rec)
            print(role,rec['intended_count'],len(ids),flush=True);roles.remove(role)
        if roles:time.sleep(5)
if __name__=='__main__':main()

