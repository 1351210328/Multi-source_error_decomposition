import hashlib
from pathlib import Path
import subprocess
import zipfile
import json

project=Path.cwd()
root=project/'项目代码'
repo=project/'geu-repo2'
cache=project/'outputs/geu-v5.3-targeted'
base='02499790b728653b6134a0941ce167d268a02d46'
entries={}
def checked(src,dst):
    line=subprocess.check_output(['git','-C',str(repo),'ls-tree',base,'--',dst]).decode()
    expected=line.split()[2]
    data=src.read_bytes()
    for candidate in (data,data.replace(b'\r\n',b'\n')):
        actual=hashlib.sha1(f'blob {len(candidate)}\0'.encode()+candidate).hexdigest()
        if actual==expected:
            entries[dst]=candidate
            return
    raise ValueError(f'Cached bytes differ from Git at {dst}')
prefixes=('geu_v5','geu_v5_1','geu_v5_2','geu_v5_2_1','geu_v5_3_1')
for v in prefixes:
    for source in (cache/'docs'/v).rglob('*.py'):
        checked(source,source.relative_to(cache).as_posix())
for rel in ('docs/geu_v5/split_manifest.json','docs/geu_v5/evidence/usd_snapshot.json.gz',
            'docs/geu_v5_1/stage_mass.jsonl','docs/geu_v5_2_1/payload_reference_supplement.csv'):
    checked(cache/rel,rel)
for src,dst in [('configs/generation_parameter_protocol.json','docs/geu_v5_3_2/generation_parameter_protocol.json'),
                ('configs/split_manifest_v531.json','docs/geu_v5_3_1/split_manifest_v531.json')]:
    checked(root/src,dst)
checked(project/'03_数据与实验/数据集/UR5_all.csv','V8/real/raw/internal/UR5_all.csv')
for name in ('production_generator.py','production_acceptance.py','refit_preflight_r.py'):
    entries['docs/geu_v5_3_2/'+name]=(root/'src/ger_v5_3_2'/name).read_bytes()
entries['INPUTS.sha256']=''.join(f'{hashlib.sha256(data).hexdigest()}  {path}\n' for path,data in sorted(entries.items())).encode()
out=root/'server_uploads/v5_3_2/ger-preflight-dec02.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as bundle:
    for path,data in entries.items(): bundle.writestr(path,data)
print(len(entries), out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())
