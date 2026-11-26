"""Replace unsupported feedback-mask coefficients with a repeat-calibrated deployment path."""
from pathlib import Path
import shutil
from inference.runtime_schema import digest, once


def apply_feedback_contract(directory):
    directory = Path(directory)
    source_root = Path(__file__).resolve().parent
    if not (directory / "acquisition_evidence.py").is_file():
        raise RuntimeError("Apply the acquisition contract first")
    modules = ("feedback_evidence.py", "support_dispersion.py")
    for name in modules:
        target = directory / name
        if target.exists():
            raise FileExistsError(target)
        shutil.copy2(source_root / name, target)
    paths = [directory / "physical_model.py"]
    if (directory / "residual_risk.py").exists():
        paths.append(directory / "residual_risk.py")
    before = {p.name:digest(p) for p in paths}
    for p in paths:
        source = once(p.read_text(), "from acquisition_evidence import support_variance",
                      "from support_dispersion import support_variance")
        if p.name == "physical_model.py":
            source = once(source, "v,m=field(r.get('joint_feedback_deg',{}),6,q)",
                          "# Trained support embeddings saw no measured joint feedback.\n"
                          "            # Independent within-condition repeats enter the covariance instead.\n"
                          "            v,m=field({},6,q)")
        p.write_text(source)
    return {"kind":"Measured feedback is encoded by repeated within-condition evidence",
            "rule":"When feedback and acquisition metadata explain the same XYZ observations, use the larger per-row excess variance without assuming independent noise sources.",
            "learned_parameters_added":0, "files_before":before,
            "files_after":{p.name:digest(p) for p in paths + [directory / n for n in modules]},
            "builder_sha256":digest(Path(__file__))}

