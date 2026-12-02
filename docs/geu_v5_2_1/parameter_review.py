"""Review bounded-design parameters. Owner approval has a separate, parameter-only scope."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from evidence_checks import validate
from geometry import ALPHAS, BETAS, TRUNCATION, TRUNC_STD
from elastic_candidate import E_DESIGN
from r_candidate import R_DESIGN, candidate_field
from geu_v5.production import ProductionBlocked, verify_owner_approval

ROOT = Path(__file__).resolve().parent
FIXTURES = ["UR5e", "M-710iC/50", "R-2000iC/165F"]
BASE = "11fface27240be132f2e3775e0cab1f80e58bf16"
# Fixed, reviewed paths. Records must bind results, executable interpretation and evidence.
REQUIRED = (
    "geometry.py", "elastic_candidate.py", "r_candidate.py", "candidate_cases.py",
    "same_field.py", "field_acceptance.json", "asset_measurement_summary.csv",
    "g_parameter_scale_mapping.csv", "elastic_precheck_79.csv", "elastic_solver_metrics.csv",
    "parameter_sensitivity_results.csv", "balance_energy.csv", "ard_axis_metrics.csv",
    "kernel_conditioning_metrics.csv", "same_field_support_query_fixture.csv",
    "parameter_evidence_registry.csv", "usd_geometry_drive.jsonl.gz", "usd_physical_attributes.jsonl.gz",
    "parameter_inventory.csv", "parameter_distribution_candidates.csv", "regression_test_report.md",
    "joint_mode_audit.csv", "field_sampling.py", "periodic_roundoff_stress.csv", "candidate_observation_hashes.csv",
    "evidence_checks.py", "test_parameter_review.py", "independent_replay.csv", "original_usd_crosscheck.csv",
    "endpoint_bound_audit.csv","endpoint_audit.py","elastic_candidate_ranges.csv","elastic_ranges.py",
    "payload_supplement.py","payload_reference_supplement.csv","test_payload.py",
)


def definitions():
    return {
        "G": {"coordinates": 30, "length_indices_zero_based": [*range(0,24,4), *range(1,24,4),24,25,26],
              "alpha": dict(zip(("low","mid","high"), ALPHAS)),
              "beta_rad": dict(zip(("low","mid","high"), BETAS)),
              "mapping": "15 length coordinates in mm = 1000 * alpha * local_m * z; 15 angle coordinates in rad = beta * z",
              "z": {"family":"independent standard normal truncated symmetrically, then divided by truncated standard deviation",
                    "cutoff_before_standardization":TRUNCATION,"sd_before_standardization":TRUNC_STD,"correlation":"I30"},
              "scope":"per installation; geometry scales fixed per representative"},
        "E": E_DESIGN,
        "R": {**R_DESIGN, "mid_covariance_xyz_mm_rot_rad":candidate_field().covariance},
    }


def make_protocol(root):
    validate(root)
    return dict(version="5.2.1",base_sha=BASE,release_type="virtual_parameter_review",
                parameter_status="SYNTHETIC_PROPOSED",technical_review="TECHNICALLY_VALIDATED",
                technical_scope={"bounded_models":FIXTURES,"mid_installations":12,
                                 "other_representatives":"partial inventory/scale/legality screening only"},
                submitted_scenario={"G":"mid","E_stiffness":"mid","R_amplitude":"mid",
                                    "R_length":"mid","R_output":"independent"},
                scenarios_are="fixed experimental controls; no probabilities over global levels",
                parameters=definitions(), owner_receipt=None,real_world_distribution="UNVERIFIED",
                full_production="BLOCKED",
                evidence_sha256={p:sha256((root/p).read_bytes()).hexdigest() for p in REQUIRED})


def reviewed_state(protocol, receipt=None):
    """Validate the candidate bytes and evidence. A receipt can only approve the bounded scope."""
    try:
        data=protocol.read_bytes()
        state=json.loads(data)
        expected=make_protocol(protocol.parent)
        if state!=json.loads(json.dumps(expected, allow_nan=False)):
            raise ProductionBlocked("Unrecognized parameter definition, report digest, scope or proposed state")
        if receipt is None:
            return "TECHNICALLY_VALIDATED"
        verify_owner_approval(receipt,data,"ger-v5.2.1-three-model-virtual-parameter-selection")
        return "OWNER_APPROVED"
    except ProductionBlocked:
        raise
    except (OSError,ValueError,TypeError,KeyError) as e:
        raise ProductionBlocked(f"Missing or malformed review evidence ({type(e).__name__})") from e


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("protocol",type=Path)
    p.add_argument("--receipt", type=Path)
    p.add_argument("--full-production",action="store_true")
    args=p.parse_args()
    if args.full_production:
        p.exit(2,"BLOCKED: parameter selection grants no full-production authorization\n")
    try:
        print(reviewed_state(args.protocol,args.receipt))
    except ProductionBlocked as e:
        p.exit(2, f"BLOCKED: {e}\n")

