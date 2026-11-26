from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
h=Path(__file__).resolve().parents[1];root=h.parents[1]
paths=[]
for g in ('base_views_v2','receipts','task_views','accepted','fast_cache_errors','freeze_audit_v1'):
 d=root/'production/strict_v1'/g
 paths.extend(p for p in d.rglob('*') if p.is_file() and not (h/'project'/p.relative_to(root)).exists())
paths.sort(key=lambda p:p.stat().st_ino)
def read(p):
 with p.open('rb') as f:
  while f.read(1024*1024):pass
with ThreadPoolExecutor(16) as ex:
 for _ in ex.map(read,paths):pass
print('prefetched',len(paths))
