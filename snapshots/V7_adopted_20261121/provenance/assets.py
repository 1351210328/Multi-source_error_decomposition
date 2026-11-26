from pathlib import Path
import hashlib,json,shutil,sys
from pxr import UsdUtils
snap=Path(__file__).resolve().parents[1]
root=snap.parents[1]
vendor=root.parent/'isaac-sim-assets'
source=root/'experiments/world_sources_v4/data/physical/standard/models'
checks={};files=set();graph={}
for model in sorted(source.glob('*.json')):
    m=json.loads(model.read_bytes());p=Path(m['asset_path'])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m['asset_sha256']
    layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(p))
    used={Path(l.realPath).resolve() for l in layers if l.realPath}
    used.update(Path(a).resolve() for a in assets)
    used.update(v for v in p.parent.rglob('*') if v.is_file())
    graph[m['robot_model']]={'entry':str(p.relative_to(vendor)),'files':sorted(str(v) for v in used),'unresolved':[str(u) for u in unresolved]}
    files.update(used)
for f in sorted(files):
    if not f.is_file():raise RuntimeError(str(f))
    dest=snap/'isaac-sim-assets'/f.relative_to(vendor)
    dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(f,dest)
    d=hashlib.sha256(f.read_bytes()).hexdigest()
    if d!=hashlib.sha256(dest.read_bytes()).hexdigest() or dest.samefile(f):raise RuntimeError(str(f))
    checks[str(dest.relative_to(snap))]=d
(snap/'provenance/asset_graph.json').write_text(json.dumps(graph,indent=2))
(snap/'provenance/assets_sha256.json').write_text(json.dumps(checks,indent=2))
print(len(graph),len(files),sum(len(v['unresolved']) for v in graph.values()))
