"""External scalar references joined to representative-only E prechecks, never to production."""
import csv
import json
import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
from elastic_candidate import E_DESIGN

ROOT = Path(__file__).resolve().parent
FANUC = "https://www.fanuc.co.jp/en/product/"
SPEC = "exact model column; Max. payload at wrist"
REFERENCES = [
    ("https://addverb.ai/collaborative-robot-syncro","Technical Specifications / GENERAL / PAYLOAD",
     {"Syncro 5":5.,"Syncro 10":10.}),
    ("https://www.fanucamerica.com/products/robot/crx-10ia-l-paint","CRX-10iA/L Paint payload",
     {"CRX-10iA/L Paint":10.}),
    ("https://www.fanucamerica.com/docs/default-source/default-document-library/2024-robot-product-overview-brochure-poster.pdf",
     "Overview poster, ER-4iA row, max payload kg",{"ER-4iA":4.}),
    ("https://www.fanucamerica.com/products/robot/lr-mate-200id-7c","General Specifications / Max Payload",
     {"LR Mate 200iD/7C":7.}),
    ("https://www.fanucamerica.com/products/robot/lr-mate-200id-7lc","General Specifications / Max Payload",
     {"LR Mate 200iD/7LC":7.}),
    (FANUC+"robot/model/f_r_mini.html","LR Mate models and M-10 models; "+SPEC,
     {"LR Mate/10-11A":10.,"LR Mate/10-11A Food/Clean":10.,"LR Mate/25-19A":25.,
      "LR Mate/25-19A Food/Clean":25.,"LR Mate/35-14A":35.,"M-10/10-16D":10.,"M-10/16-11D":16.}),
    (FANUC+"robot/f_r_large.html","M-950 and M-1000 tables; "+SPEC,
     {"M-950/500F-28A":500.,"M-1000/1000F-33A":1000.,"M-1000/550F-46A":550.}),
    (FANUC+"catalog/pdf/robot/RM-710iC%28E%29-12.pdf","M-710iC brochure, Features and model-specific payload capacity",
     {"M-710iC/12L":12.,"M-710iC/20M":20.,"M-710iC/45M":45.,"M-710iC/50S":50.}),
    (FANUC+"catalog/pdf/robot/Roboti%28E%29-44.pdf","Robot i series, M-710iD and R-2000iC/iD model specification tables; "+SPEC,
     {"R-2000iC/125L":125.,"R-2000iC/165R":165.,"R-2000iC/190S":190.,"R-2000iC/210WE":210.,
      "R-2000iC/270F":270.,"R-2000iC/270R":270.,"R-2000iD/100FH":100.,"M-710iD/70":70.,"R-2000iC/100P":100.}),
    ("https://www.fanuc.eu/eu-en/product/robot/m-710ic50e","M-710iC/50E / Robot Payload",
     {"M-710iC/50E":50.}),
    ("https://www.ufactory.cc/products/ufactory-lite-6","Specifications / Payload (600 g converted to kg)",
     {"Lite 6":.6}),
    ("https://www.ufactory.cc/products/ufactory-850","850 model, Payload / Reach 5 kg / 850 mm",
     {"UFACTORY 850":5.}),
    ("https://www.universal-robots.com/manuals/EN/HTML/SW5_20/Content/prod-usr-man/complianceUR3e/H_g5_sections/appendix_g5/tech_spec_data.htm",
     "SW5.20 Technical Specifications UR3e, 500 mm model, Maximum payload",{"UR3e":3.}),
    ("https://s3-eu-west-1.amazonaws.com/ur-support-site/105310/99241_UR3_User_Manual_en_Global.pdf",
     "Original UR3 CB-Series SW3.15 manual, PDF page 86 of 231, Maximum payload",{"UR3":3.}),
    ("https://www.yaskawa.eu.com/Global%20Assets/Downloads/Brochures_Catalogues/Robotics/MOTOMAN_Robots/nex-series/Yas_2S_NEX4_E_Floor.pdf",
     "Specifications NEX4 / Max. payload [kg]; YR-N1-06VX4-C00",{"NEX4":4.}),
    ("https://resources.mecademic.com/en/doc/MC-UM-MECA500/latest/manual/technical-specifications.html",
     "Table 7 (R3 and R4) / Rated payload; also see Figures 19/20 for CoG limits",{"Meca500 R4":.5}),
    ("https://docs.xarm.ufactory.cc/8.technical_specifications.html",
     "8.3 xArm6 Specifications / Max Payload",{"xArm 6":5.}),
]
GAPS = {"Z1":("https://www.unitree.com/z1/","Parameter, Z1 AIR 2 kg / Z1 PRO >=3 kg. Variant not bound by frozen representative evidence"),
        "JACO² J2N6S300":("","No matched J2N6S300 rating tied to posture/holding conditions verified")}


@lru_cache(maxsize=1)
def _frozen_identities():
    from field_cases import models, V5
    if sha256((V5/"evidence/usd_snapshot.json.gz").read_bytes()).hexdigest() != "0a5d9525756b3cbcb4d9cb32c141989828b6241904eebad70fdb6459d47d3fb1":
        raise ValueError("Frozen USD snapshot differs from the rated-asset reference")
    return {g["path"]:(g["signature"],m["audit"]["sha"],m["label"],m.get("historical_reference_payload_kg"))
            for g,m in models()}


def candidate_rating(model, group, stage, *, historical_only=False):
    """Resolve exact frozen representative, then prefer its audited snapshot scalar."""
    path=group["path"]
    expected=_frozen_identities().get(path)
    actual=(group["signature"],model["asset_sha256"],model["label"],model["historical_reference_payload_kg"])
    if (expected != actual or path != model["path"] or path != stage["path"]
            or model["asset_sha256"] != stage["source_sha256"] or model["audit"]["sha"] != stage["source_sha256"]):
        raise ValueError("Rating requires pinned representative path, digest and FK signature")
    rating=expected[3]
    if rating is None:
        if historical_only:
            raise ValueError("Missing historical payload reference")
        hits=[values[model["label"]] for _,_,values in REFERENCES if model["label"] in values]
        if len(hits)!=1:
            raise ValueError("Missing or ambiguous model-specific manufacturer payload")
        rating=hits[0]
    if not np.isfinite(float(rating)) or float(rating)<=0:
        raise ValueError("Invalid rated payload")
    return float(rating)


def supplement(out):
    ref = {name:(float(rating),url,section) for url,section,values in REFERENCES for name,rating in values.items()}
    with (ROOT/"asset_measurement_summary.csv").open(encoding="utf8",newline="") as f:
        missing = [x for x in csv.DictReader(f) if not x["historical_payload_reference_kg"]]
    with (ROOT/"elastic_precheck_79.csv").open(encoding="utf8",newline="") as f:
        precheck = {x["model"]:x for x in csv.DictReader(f)}
    if set(ref).intersection(GAPS) or set(ref)|set(GAPS) != {m["model"] for m in missing}:
        raise ValueError("Scalar evidence does not cover the frozen missing-rating inventory exactly")
    rows = []
    for m in missing:
        name=m["model"]
        rating,src,loc = ref[name] if name in ref else (None,*GAPS[name])
        e = precheck[name]
        if e["signature"]!=m["signature"] or e["stage_sha"]!=m["asset_sha256"]:
            raise ValueError("Representative mismatch between scale and mass evidence")
        mass_complete=bool(m["moving_mass_kg"])
        bound,center=[],[]
        if rating and mass_complete:
            fixed=np.asarray(json.loads(e["self_plus_test_tool_ceiling_nm"]))
            slope=np.asarray(json.loads(e["additional_ceiling_nm_per_kg"]))
            bound=fixed+.5*rating*slope
            center=bound/E_DESIGN["reference_angle_rad_by_stiffness"]["mid"]
            if len(center)!=6 or np.any(~np.isfinite(center)) or np.any(center<=0):
                raise ValueError("Invalid conditional stiffness")
        write_vec=lambda a: json.dumps(list(a),separators=(",",":")) if len(a) else ""
        rows.append(dict(model=name,asset=m["asset"],asset_sha256=m["asset_sha256"],fk=m["signature"],
                         manufacturer_scalar_rating_kg=rating,source_type="EXTERNAL_REFERENCE" if rating else "MISSING",
                         source=src,source_location_or_gap=loc,grade="B" if rating else "Missing",
                         six_load_max_additional_kg=.5*rating if rating else "",complete_moving_mass=mass_complete,
                         conditional_bound_Nm=write_vec(bound),conditional_mid_K_Nm_per_rad=write_vec(center),
                         calculation_status="PASS" if len(center) else "BLOCKED",physical_qualification="BLOCKED",
                         scope="rated scalar only; standard rating without optional uprating; fixture tool and offsets; no per-pose envelope, static compliance evidence, or owner approval"))
    with out.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    supplement(parser.parse_args().output)

