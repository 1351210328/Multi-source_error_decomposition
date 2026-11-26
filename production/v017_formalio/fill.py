import json,sys,time,traceback
from pathlib import Path
code_root=Path(__file__).resolve().parents[1];root=code_root/'strict_v1';sys.path.insert(0,str(code_root))
from fast_scene import ensure_cache
shard=int(sys.argv[1]);failed=set()
while not (root/'STOP_FAST_INDEX').exists():
    for receipt in (root/'receipts').glob('*.json'):
        fid=receipt.stem
        if int(fid[-8:],16)%3!=shard or fid in failed or (root/'fast_cache'/receipt.name).exists():continue
        try:ensure_cache(fid,root)
        except Exception as error:
            failed.add(fid);traceback.print_exc()
            (root/'fast_cache_errors'/receipt.name).write_text(json.dumps(dict(id=fid,error=repr(error),trace=traceback.format_exc()),indent=2))
    time.sleep(8)
