"""Exercise the public calibration family before policy selection; mode-independent bypass."""
from rebuild_v7_20261121.training.model import predict as frozen
from total_preserve_20261121.mix import correction

def predict(model, public):
    base=frozen(model,public,refine=True)
    # No policy is supplied. The ineligible branch must return before using one.
    out,details=correction(model,public,base,policy=None)
    if out is not base or details is not None:
        raise ValueError('Expected original frozen result on these preregistered episodes')
    return out

