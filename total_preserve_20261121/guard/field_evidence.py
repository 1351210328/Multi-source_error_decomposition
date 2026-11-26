"""Reconcile frozen supplementary and official benchmark evidence."""
from pathlib import Path
import csv, hashlib, json
H=Path(__file__).resolve().parent
D=H.parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    locked={}
    for line in (D/'field_lock.sha256').read_text().splitlines():
        sig, path=line.split(maxsplit=1)
        assert sig==sha(D/path),path
        locked[path]=sig
    cov=read(H/'domain_audit.json');pairs=read(H/'domain_validation.json');fw=read(H/'field_forward.json')
    assert (fw['adapter']=='total_preserve_20261121.field_release.forward' and fw['adapter_file_sha256']==locked['field_release.py'])
    assert sum(cov['active_episodes'].values())==0 and cov['episodes']==pairs['episodes_reconciled']
    for path,sig in cov['hashes'].items():
        assert sha(D.parent/path)==sig,path
    assert sha(D/'physical/candidate.py')==cov['hashes']['total_preserve_20261121/physical/candidate.py']
    docs={}; collected=[D/'field_lock.sha256',H/'domain_audit.json',H/'domain_validation.json',H/'field_forward.json']
    for role in ('calibration','heldout_model'):
        root=H/('field_'+role);status=read(root/'COMPLETE.json');spec=read(root/'run_spec.json')
        assert spec['policy']==locked['field_selection.json'] and spec['code_sha']==locked['field_release.py']
        assert status['metric_csv_sha']==sha(root/'source_metrics.csv') and status['paired_data_sha']==sha(root/'paired_cases.json')
        with (root/'source_metrics.csv').open() as f:rows=list(csv.DictReader(f))
        bad=[r for r in rows if r['nondegraded']!='True']
        assert all(r['source']=='unknown' for r in bad)
        docs[role]={'summary':status,'failed_axis_groups':len(bad),'worst_full_population':[
            {k:r[k] for k in ('axis','before_hit','after_hit','before_mae','after_mae','before_rms','after_rms')}
            for r in bad if r['budget']=='all' and r['mask']=='all']}
        collected+=list(root.glob('*.json'))+[root/'source_metrics.csv']
    evidence={'closed_source_preservation_in_published_wide_support_inputs':True,'official_gate_episodes':sum(cov['episodes'].values()),
              'official_queries_including_repeated_conditions':sum(cov['query_exposures'].values()),'official_activated':0,
              'forward_bitwise_sample_pairs':fw['sample_counts'],'forward_bitwise_query_count':fw['total_query_exposures'],
              'local':docs,'passes_all_scored_source_endpoints':all(x['summary']['strict_axes_all_budget_mask_cells_pass'] for x in docs.values()),
              'files':{str(p.relative_to(D)):sha(p) for p in collected}}
    (H/'field_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(evidence['forward_bitwise_query_count'],evidence['passes_all_scored_source_endpoints'])
if __name__=='__main__':main()
