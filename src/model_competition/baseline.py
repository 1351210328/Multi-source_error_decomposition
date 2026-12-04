"""Full deterministic Train fit shared by the competition and the controls."""
import argparse
from pathlib import Path
import time

import numpy as np
import scipy

from src.models.ger_v0.data import ROOT, Production, json_read, digest
from src.models.ger_v0.train import Settings, fit, write_json, revision

CONFIG = ROOT / "configs/model_competition/A.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    data = Production(args.dataset)
    settings = Settings(**json_read(CONFIG))
    if settings.gp_installations != len(data.records("Train")) or len(settings.ridge_alphas) != 1:
        raise ValueError("Expected a predeclared single ridge penalty and all Train fields")
    out = args.output.resolve()
    if out.is_relative_to(data.root) or out.is_relative_to(ROOT):
        raise ValueError("Use an independent artifact directory")
    out.mkdir(parents=True, exist_ok=False)
    controls = {}
    models, scales, cuts, report = fit(data, settings, competition=controls)
    model = models[settings.ridge_alphas[0]]
    model.save(out / "model.npz")
    with (out / "B0.npy").open("xb") as stream:
        np.save(stream, controls["B0"], allow_pickle=False)
    import resource  # Linux production server
    write_json(out / "training.json", {
        "commit": revision(), "fingerprint": data.fingerprint, "config_sha256": digest(CONFIG),
        "numpy": np.__version__, "scipy": scipy.__version__, "deterministic": True,
        "scales": {name: scale.tolist() for name, scale in scales.items()}, "cuts": cuts.tolist(),
        "model_sha256": digest(out / "model.npz"), "B0_sha256": digest(out / "B0.npy"),
        "elapsed_s": time.monotonic() - start, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "ridge_coefficients": model.coefficients.size, **report})
    print(report, flush=True)


if __name__ == "__main__":
    main()
