from pathlib import Path
from hashlib import sha256
import json,shutil
r=Path.cwd();d=r/"experiments/public_metadata_v1"
v=r/"inference/runtime_validation.py";e=r/"inference/export_selected.py"
orig=json.loads((d/"registration.json").read_bytes())["files"]
for p in (v,e):
    if sha256(p.read_bytes()).hexdigest()!=orig[str(p.relative_to(r))]:raise ValueError("Preclassification source mismatch")
    shutil.copy2(p,d/("registered_"+p.name))
s=v.read_text()
s=s.replace('    if width == 1:', '    if width in (None, 1):',1)
key='    if width == 1 and m == 1 and name in ("mass_kg", "measurement_precision_mm"):'
ins='''    if width is not None and isinstance(m, list) and isinstance(v, list):
        for flag, item in zip(m, v):
            if flag == 1 and not finite_public_number(item):
                raise ValueError(f"{name} requires a finite number for every observed component")
    if name == "repeat_index" and m == 1:
        if not finite_public_number(v) or v < 0 or not float(v).is_integer():
            raise ValueError("repeat_index requires a nonnegative integer")
'''
assert s.count(key)==1;s=s.replace(key,ins+key)
old='    source.write_text(code.replace(key, normalized))'
new='''    vector_start = "def vector(value, n, name):"
    checked_vector = """def finite_public_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (OverflowError, ValueError):
        return False


def vector(value, n, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != n or not all(finite_public_number(x) for x in value):
        raise ValueError(f"{name} requires {n} finite numeric components")
"""
    if code.count(vector_start) != 1:
        raise ValueError("Unexpected numeric-vector validation source")
    source.write_text(code.replace(key, normalized).replace(vector_start, checked_vector))'''
assert s.count(old)==1;s=s.replace(old,new)
s=s.replace('not np.isfinite(v) or v < 0','not finite_public_number(v) or v < 0').replace('and np.isfinite(v))','and finite_public_number(v))')
v.write_text(s)
s=e.read_text();old='    if reg.is_file():shutil.copy2(reg,save_to/"acquisition_registration.json")'
assert s.count(old)==1
s=s.replace(old,old+'\n    amendment=reg.with_name("boundary_amendment.json")\n    if amendment.is_file():shutil.copy2(amendment,save_to/"boundary_amendment.json")')
e.write_text(s)

