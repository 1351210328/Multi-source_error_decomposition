"""Create matched-budget comparison tables from frozen same-workspace reports."""
from pathlib import Path
import csv,json
H=Path(__file__).resolve().parent
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def primary(p):
    return {(r['arm'],int(r['budget'])):r for r in rows(p) if r['mode'] in ('local','local_known')}
def write(p,rs):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
def run():
    ref={(r['site'],int(r['budget'])):r for r in rows(H/'experts/historical_envelope.csv')}
    refs={(r['arm'].replace('KR300-','W'),int(r['budget'])):float(r['reference_mm']) for r in rows(H/'reference_candidate/real_scores.csv')}
    fields=primary(H/'field_formal/real.csv');gps=primary(H/'experts/diagnostic_scores/real.csv')
    env=primary(H/'physical/envelope_release/real.csv');envmax=primary(H/'physical/envelope_max_release/real.csv')
    tab=[]
    for k,r in ref.items():
        b=float(fields[k]['base']);best=float(r['project_mae_mm'])
        d=dict(site=k[0],support=k[1],best_prior_code=best,prior_version=r['project'],reconstructed=b)
        for term,rr in [('GP',gps),('dev_fitted',fields),('envelope95',env),('envelope_max',envmax)]:
            assert abs(float(rr[k]['base'])-b)<1e-12
            d[term]=float(rr[k]['new'])
        d['reference']=refs[k];d['remaining_gap']=d['envelope_max']-best;d['changed_query_exposures']=int(envmax[k]['changed']);d['query_exposures']=int(envmax[k]['n']);tab.append(d)
    assert len(tab)==24
    write(H/'matched_real.csv',tab)
    print([(c,sum(r[c]<=r['best_prior_code']+1e-12 for r in tab),sum(r[c]<r['reconstructed']-1e-12 for r in tab)) for c in ('reconstructed','GP','dev_fitted','envelope95','envelope_max','reference')])
if __name__=='__main__':run()

