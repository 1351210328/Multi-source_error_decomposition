"""One-time correction of a writer in the post-generation provenance verifier, with prior signatures retained."""
from pathlib import Path
import hashlib,json,os,py_compile
v=Path(__file__).resolve().parents[1]
g=v/'generation'
protocol=v/'protocol'
source=g/'verify_freshness.py'
lock=protocol/'generation_software.json'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads(lock.read_bytes())
for name,digest in a['source_sha256'].items():
    assert sha(g/name)==digest,name
before=sha(source)
old=source.read_text()
broken="json.dumps(r,sort_keys=True)+"+chr(39)+chr(10)+chr(39)+" for r in saved"
fixed="json.dumps(r,sort_keys=True)+chr(10) for r in saved"
assert old.count(broken)==1
pre=protocol/'generation_software_before_verifier_fix.json'
assert not pre.exists()
pre.write_bytes(lock.read_bytes())
snapshot=v/'archive/verify_freshness_before_fix.txt'
snapshot.write_bytes(source.read_bytes())
tmp=source.with_suffix('.new')
tmp.write_text(old.replace(broken,fixed))
py_compile.compile(str(tmp),doraise=True)
os.replace(tmp,source)
a['source_sha256'][source.name]=sha(source)
a['postrun_verifier_correction']={'original':before,'corrected':sha(source),'original_software_lock':sha(pre),'reason':'Fixed a split string literal when writing JSONL in the post-generation verifier. All other source files and assets retained the original recorded digest. Independent audits and training inputs are untouched.'}
temp=lock.with_suffix('.tmp')
temp.write_text(json.dumps(a,indent=2,sort_keys=True)+chr(10))
os.replace(temp,lock)
print(a['postrun_verifier_correction'])

