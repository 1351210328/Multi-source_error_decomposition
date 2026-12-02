"""One-off, non-destructive archival of the initial 2026-12-02 local inventory."""
from pathlib import Path, PurePosixPath
import collections, datetime, gzip, hashlib, json, os, tarfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / '项目代码' / 'manifests' / '20261202_sync'
ARCHIVE = ROOT / '项目代码' / 'logs' / 'local-preservation.tar.gz'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

rows=[json.loads(line) for line in (BASE/'local_before.jsonl').read_text(encoding='utf8').splitlines()]
by_path={r['path']:r for r in rows}
old=json.loads((BASE/'local_server_only_candidates.json').read_text(encoding='utf8'))['files']
selected={r['path']:list(r['reasons']) for r in old}
for row in rows:
    p=row['path']; q=PurePosixPath(p); low=p.lower(); reasons=[]
    if '/数据集/' in p and low.endswith('.csv'):reasons.append('raw_robot_observation_csv')
    if '/data/' in low and q.name.startswith('scene') and low.endswith('.csv'):reasons.append('full_virtual_scene_observations')
    if q.name in ('geu-v53.zip','geu-v53-full.zip'):reasons.append('historical_mixed_source_and_data_archive')
    if low.endswith('.tar.gz'):reasons.append('historical_experiment_archive')
    if low.endswith('.whl'):reasons.append('downloaded_wheel_cache')
    if p=='outputs/tree.json':reasons.append('large_intermediate_tree_metadata')
    if reasons:selected.setdefault(p,[]).extend(reasons)

conflicts=[]; files=[]
for rel in sorted(selected):
    row=by_path[rel]; path=ROOT/rel
    if path.is_symlink() or not path.is_file():
        conflicts.append({'path':rel,'reason':'missing_or_symlink'});continue
    if not path.resolve().is_relative_to(ROOT.resolve()):
        conflicts.append({'path':rel,'reason':'outside_root'});continue
    actual=sha(path)
    if actual!=row['sha256'] or path.stat().st_size!=row['size_bytes']:
        conflicts.append({'path':rel,'reason':'changed_since_inventory','expected':row['sha256'],'actual':actual});continue
    files.append(dict(row,reasons=selected[rel],archive_member=rel,verified_before_packaging=True,
                      preserve_lightweight_summary_locally=path.name=='run_summary.json'))

if conflicts:
    (BASE/'local_migration_conflicts.json').write_text(json.dumps(conflicts,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    raise SystemExit(f'STOP: {len(conflicts)} source files differ from initial inventory; no archive created')
if ARCHIVE.exists() or ARCHIVE.with_suffix('.gz.partial').exists():raise SystemExit('STOP: archive or partial already exists; no overwrite')
ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
partial=ARCHIVE.with_suffix('.gz.partial')
with partial.open('xb') as raw, gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0,compresslevel=1) as zipped, tarfile.open(fileobj=zipped,mode='w') as archive:
    for row in files:archive.add(ROOT/row['path'],arcname=row['archive_member'],recursive=False)
with tarfile.open(partial,'r:gz') as archive:
    members=archive.getmembers()
    if len(members)!=len(files):raise RuntimeError('Archive member count mismatch')
    expected={r['path']:r for r in files}
    for member in members:
        if not member.isfile() or member.name not in expected:raise RuntimeError('Unexpected archive member')
        h=hashlib.sha256(); stream=archive.extractfile(member)
        for part in iter(lambda:stream.read(1024*1024),b''):h.update(part)
        if h.hexdigest()!=expected[member.name]['sha256']:raise RuntimeError('Packaged content changed: '+member.name)
partial.rename(ARCHIVE)
archive_record={'path':str(ARCHIVE.relative_to(ROOT)).replace('\\','/'),'size_bytes':ARCHIVE.stat().st_size,'sha256':sha(ARCHIVE),'members_verified':len(files),'contains_only_initial_inventory':True}
plan={'schema_version':1,'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_root':str(ROOT),'initial_inventory_sha256':sha(BASE/'local_before.jsonl'),'original_files':len(rows),'original_bytes':sum(r['size_bytes'] for r in rows),'candidate_files':len(files),'candidate_bytes':sum(r['size_bytes'] for r in files),'archive':archive_record,'source_deletions_performed':False,'server_transfer_performed':False,'required_before_local_removal':'Independent server extraction plus every-member SHA256 verification; preserve local lightweight summaries separately.','files':files}
(BASE/'local_migration_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
summary={k:v for k,v in plan.items() if k!='files'}
summary['reason_counts']=dict(collections.Counter(reason for row in files for reason in row['reasons']))
summary['preserve_local_summary_paths']=[row['path'] for row in files if row['preserve_lightweight_summary_locally']]
summary['preserved_categories']=['PDF papers','DOCX/PPTX documents','documentation PNG images','all source code','all configuration and physical metadata','lightweight aggregate statistics outside archived raw run directories']
(BASE/'migration_plan_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['preserve_local_summary_paths','preserved_categories']},ensure_ascii=False))
