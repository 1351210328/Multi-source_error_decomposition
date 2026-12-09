"""Read-only Git tree inventory. Git times are snapshot commit times, not mtimes."""
from pathlib import Path
import collections, hashlib, json, posixpath, re, subprocess, urllib.parse

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / 'geu-repo2'
OUT = ROOT / '项目代码' / 'manifests' / '20261202_sync'
OUT.mkdir(parents=True, exist_ok=True)

def git(*args):
    return subprocess.check_output(['git', '-C', str(REPO), *args])

def classify(path):
    p = path.lower()
    if p.endswith(('.py','.sh','.ps1','.bat','.xacro','.urdf')): return 'code'
    if p.endswith(('.md','.rst','.pdf','.docx','.pptx')): return 'documentation'
    if p.endswith(('.npz','.npy','.pt','.pth','.ckpt','.tar.gz','.zip')): return 'data_or_binary_result'
    if 'raw/' in p or '/数据集/' in path: return 'raw_data_or_provenance'
    if any(t in p for t in ['protocol','config','manifest','mapping','nominal_assets','models/','geometry_drive','physical_attributes']): return 'configuration_or_asset_metadata'
    return 'result_or_statistics'

def removal_reason(path,size):
    p=path.lower()
    if path.startswith('docs/geu_v5'): return None  # Frozen strategy, physics evidence and metadata remain untouched.
    if p.endswith(('.py','.sh','.md','.rst','.xacro','.urdf')) or Path(path).name in ('LICENSE','NOTICE'): return None
    if p.endswith(('.npz','.npy','.pt','.pth','.ckpt','.tar.gz','.zip','.h5','.hdf5','.parquet')): return 'binary dataset/checkpoint/archive belongs on server'
    if (('/raw/' in p or '/数据集/' in path) and p.endswith(('.csv','.xlsx','.xls','.mat'))): return 'raw robot observations belong on server'
    if any(t in p for t in ['/generation/checks/','/generation/receipts/','/generated/receipts/','/training/ledger/']): return 'complete per-item simulation/training receipts; preserve aggregate audit in Git'
    if p.endswith(('/axis_accuracy.csv','/total_accuracy.csv','/source_response.csv')): return 'per-observation evaluation table; aggregate study report remains in Git'
    if p.endswith('.log'): return 'reproducible execution log belongs on server'
    if '/training/' in p and p.endswith('/results.json'): return 'full per-example training evaluation results'
    if ('/results/sim/' in p or '/sim/results/' in p) and p.endswith(('/development.json','/test.json','/heldout_model.json')): return 'full simulation evaluation results'
    if p.endswith('/results/real/cases.json'): return 'per-case real evaluation result'
    return None

cache={}; readmes={}; versions={}; removals=[]
proc=subprocess.Popen(['git','-C',str(REPO),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def blob(oid):
    proc.stdin.write((oid+'\n').encode());proc.stdin.flush()
    line=proc.stdout.readline().split()
    if len(line)!=3: raise RuntimeError(line)
    data=proc.stdout.read(int(line[2])); assert proc.stdout.read(1)==b'\n'
    return data

for name,ref in [('latest','HEAD'),('main','origin/main')]:
    sha=git('rev-parse',ref).decode().strip(); stamp=git('show','-s','--format=%cI',sha).decode().strip()
    rows=[]
    for entry in git('ls-tree','-rlz',sha).split(b'\0'):
        if not entry: continue
        meta,p=entry.split(b'\t',1); mode,kind,oid,size=meta.split(); path=p.decode('utf8');oid=oid.decode();size=int(size)
        if oid not in cache:
            data=blob(oid);cache[oid]=hashlib.sha256(data).hexdigest()
            if path.lower().endswith('readme.md'):readmes[oid]=data.decode('utf8',errors='replace')
        elif path.lower().endswith('readme.md') and oid not in readmes:readmes[oid]=blob(oid).decode('utf8',errors='replace')
        v=re.search(r'(?:geu_v[0-9_]+|V[89])',path)
        reason=removal_reason(path,size)
        row={'path':path,'size_bytes':size,'sha256':cache[oid],'git_blob_oid':oid,'git_snapshot_commit':sha,'git_snapshot_commit_time':stamp,'mtime_utc':None,'mtime_note':'Git does not preserve filesystem mtime','file_type':''.join(Path(path).suffixes),'version':v.group(0) if v else 'shared_or_legacy','category':classify(path),'sync_action':'archive_on_server_exclude_current_tree' if reason else 'retain','reason':reason}
        rows.append(row)
        if name=='latest' and reason:removals.append(row)
    with (OUT/f'github_{name}_before.jsonl').open('w',encoding='utf8',newline='\n') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    paths={r['path'] for r in rows}; dirs={posixpath.dirname(p) for p in paths}
    bad=[];count=0
    for row in rows:
        if not row['path'].lower().endswith('readme.md'):continue
        for target in re.findall(r'\[[^\]]*\]\(([^\s)]+)(?:\s+[^)]*)?\)',readmes[row['git_blob_oid']]):
            if re.match(r'^[a-z]+:',target) or target.startswith('#'):continue
            target=urllib.parse.unquote(target.split('#')[0].strip('<>'))
            if not target:continue
            count+=1; resolved=posixpath.normpath(posixpath.join(posixpath.dirname(row['path']),target))
            if resolved not in paths and not any(p.startswith(resolved.rstrip('/')+'/') for p in paths):bad.append({'readme':row['path'],'target':target,'resolved':resolved})
    versions[name]={'commit':sha,'git_commit_time':stamp,'files':len(rows),'bytes':sum(r['size_bytes'] for r in rows),'sha256_complete':True,'categories':dict(collections.Counter(r['category'] for r in rows)),'readme_relative_links_checked':count,'readme_broken_links':bad}
proc.stdin.close();proc.wait()
(OUT/'removal_paths.json').write_text(json.dumps([{'path':r['path'],'size_bytes':r['size_bytes'],'sha256':r['sha256'],'git_blob_oid':r['git_blob_oid'],'reason':r['reason']} for r in removals],ensure_ascii=False,indent=2)+'\n',encoding='utf8')
versions['recommended_archive']={'files':len(removals),'bytes':sum(r['size_bytes'] for r in removals),'reasons':dict(collections.Counter(r['reason'] for r in removals)),'prerequisite':'Verified immutable server copy before current branch removal. Historical Git commits are not rewritten.'}
versions['policy_notes']=['All docs/geu_v5* content intentionally retained, including mandatory USD metadata JSON.GZ and physics fixtures.','V8/V9 code, designs, aggregate summaries, provenance and licenses retained.','Git commit time denotes snapshot time, not last modification of an individual file.']
(OUT/'github_audit.json').write_text(json.dumps(versions,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:{n:v[n] for n in ['commit','files','bytes','readme_relative_links_checked']} for k,v in versions.items() if k in ('latest','main')},ensure_ascii=False))
print(json.dumps(versions['recommended_archive'],ensure_ascii=False))
