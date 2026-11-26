"""Create the combined physical model from the recorded v010 and v011 sources."""
from pathlib import Path
from hashlib import sha256
import json
import shutil
root=Path("versions")
out=root/"v012"
out.mkdir()
def replace_once(text,old,new):
    if text.count(old)!=1:raise RuntimeError(old)
    return text.replace(old,new)
for name in ("model","completion","direct_geometry","geometry","physical_model","pose_kernel","robust_connection","tangent",
             "mechanism_extension","residual_risk","test_batch","test_model"):
    shutil.copy2(root/"v010"/(name+".py"),out/(name+".py"))
shutil.copy2(root/"v011"/"paired_load.py",out/"paired_load.py")
shutil.copy2(root/"v011"/"test_paired_load.py",out/"test_paired_load.py")
m=out/"model.py"
s=m.read_text()
loc=s.index("def pose_groups(")
end=s.index("def field_coverage",loc)
(out/"support_layout.py").write_text('"""Pose-group membership and loss-free query views shared by support-conditioned estimators."""\nimport hashlib\nimport torch\n\n\n'+s[loc:end])
m.write_text(s[:loc]+"from support_layout import pose_groups, as_query\n\n\n"+s[end:])
p=out/"residual_risk.py"
s=p.read_text().replace("import torch\n","import torch\nfrom support_layout import pose_groups, as_query\n")
p.write_text(replace_once(s,"        from model import pose_groups,as_query\n",""))
p=out/"physical_model.py"
s=p.read_text()
for src,dst in [
("from tangent import calibration_tangents","from paired_load import PairedLoadProjection\nfrom tangent import calibration_tangents"),
("        self.robust = robust","        self.paired_load = PairedLoadProjection()\n        self.paired_enabled = True\n        self.robust = robust"),
("        tau=(torch.cross(axes,flange_pos[:,None]+com[:,None]-origins,dim=-1)*force).sum(-1)*mass[:,None]\n        joint=torch.cat((jv,axes),dim=2).transpose(1,2)",None),
("        scene_rec={k:completion_record",'''        for token, identifiable in pair_info.get("mass_identifiable", {}).items():
            group_ok[token][0] = group_ok[token][0] and identifiable
        scene_rec={k:completion_record'''),
("dict(diagnostics,**residual_diagnostics)","dict(diagnostics,**residual_diagnostics,**pair_info)")]:
    if dst is None:
        other=(root/"v011/physical_model.py").read_text()
        begin=other.index("        torque_per_kg=")
        stop=other.index("        elastic=",begin)
        dst=other[begin:stop].rstrip("\n")
    s=replace_once(s,src,dst)
p.write_text(s)
p=out/"paired_load.py"
s=p.read_text()
a=s.index("        if diagnostics:\n")
b=s.index("        return updated,meta",a)
s=s[:a]+'''        # The profiled data likelihood can have flat directions even when a
        # prior-regularized solution is unique. Certify only data-informed
        # absolute masses on the public completion interface.
        with torch.no_grad():
            projection = torch.linalg.pinv(Z) @ X
            centered = X - Z @ projection
            _, singular, right = torch.linalg.svd(centered, full_matrices=centered.shape[0] < centered.shape[1])
            threshold = max(float(singular[0])*1e-6, 1e-7) if len(singular) else 1e-7
            rank = int((singular > threshold).sum())
            flat = right[rank:].square().sum(0)
            meta["mass_identifiable"] = {token:bool(flat[i] < 1e-5) for i,token in enumerate(free)}
            if diagnostics:
                meta.update(paired_profiled_mass_rank=rank,paired_mass_nullity=len(free)-rank,
                            paired_active_bounds=int((active!=0).sum()),paired_hidden_mass_groups=len(free))
'''+s[b:]
p.write_text(s)
(out/"ancestry.json").write_text(json.dumps({str(src):sha256(src.read_bytes()).hexdigest()
    for ver in ("v009","v010","v011") for src in sorted((root/ver).glob("*.py"))},indent=2)+"\n")

