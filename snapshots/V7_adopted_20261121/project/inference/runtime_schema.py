"""Build a traceable inference-only source overlay for acquisition evidence absent in the training tables."""
from hashlib import sha256
from pathlib import Path
import shutil


def digest(path):return sha256(path.read_bytes()).hexdigest()


def once(text,old,new):
    if text.count(old)!=1:raise ValueError("Training-source contract mismatch: "+old[:100])
    return text.replace(old,new)


def apply_acquisition_contract(directory):
    directory=Path(directory)
    src=directory/"physical_model.py"
    module=Path(__file__).with_name("acquisition_evidence.py")
    if (directory/"acquisition_evidence.py").exists():raise FileExistsError("Evidence overlay already present")
    shutil.copy2(module,directory/module.name)
    original={src.name:digest(src)}
    s=src.read_text()
    prefix="from completion import completion_record, conditional_resolutions"
    s=once(s,prefix,prefix+"\nfrom acquisition_evidence import support_variance")
    mark="        fb=[]; quality=[]"
    s=once(s,mark,"        acquisition_variance,acquisition_diagnostics=support_variance(support,q)\n"+mark)
    old="""            dq,dm=field(r.get('data_quality',{}),1,q)
            ri,rm=field(r.get('repeat_index',{}),1,q)
            method=r.get('measurement_method',{})
            label=str(method.get('value') or '').lower()
            batch=r.get('batch_token',{}).get('value')
            # Batch and repetition affect evidence through matching properties, never ID rank.
            batch_fraction=sum(1 for row in support if batch is not None and row.get('batch_token',{}).get('value')==batch)/max(ns,1)
            quality.append(torch.cat((precision.log1p(),pm,dq,dm,ri.log1p(),rm,
                new([float('laser' in label), float('stereo' in label or 'binocular' in label),batch_fraction]))))"""
    new="""            ri,rm=field(r.get('repeat_index',{}),1,q)
            # The training data supplied no validated per-instrument, quality or batch
            # decay coefficients. Their measured stratum information enters the
            # observation covariance through the explicit availability-aware encoder.
            quality.append(torch.cat((precision.log1p(),pm,new([0.,0.]),ri.log1p(),rm,new([0.,0.,0.]))))"""
    s=once(s,old,new)
    mark="            nvar=noise.square()+supplied[si].square()*quality[si,1]*(di<3)"
    s=once(s,mark,mark+"\n            if acquisition_diagnostics['active']:\n                nvar=nvar+acquisition_variance[si]*(di<3)")
    marker="        return result"
    s=once(s,marker,"        if return_diagnostics:\n            result['diagnostics']['acquisition_evidence']=acquisition_diagnostics\n"+marker)
    src.write_text(s)
    residual=directory/"residual_risk.py"
    if residual.exists():
        original[residual.name]=digest(residual);s=residual.read_text()
        s=once(s,"import torch\n","import torch\nfrom acquisition_evidence import support_variance\n")
        mark="    diagonal=shared_noise.square().expand(n)+supplied.square()+2e-5"
        s=once(s,mark,mark+"\n    acquisition_variance,metadata=support_variance(inputs['support'],physical)\n    if metadata['active']:\n        diagonal=diagonal+acquisition_variance")
        residual.write_text(s)
    return {"type":"explicit acquisition metadata and repeat-estimated relative variances",
            "learned_parameters_added":0,"training_files_before":original,
            "files_after":{n:digest(directory/n) for n in [*original,"acquisition_evidence.py"]},
            "builder_sha256":digest(Path(__file__)),"reference_domain":
            "One synthetic measurement category mixed with absent labels, or only absent categories; no supplied quality or batch. Original feature values are zero in this domain and the additional covariance is exactly zero."}

