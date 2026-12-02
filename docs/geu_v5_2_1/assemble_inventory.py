"""Build auditable tables from measured assets, checked candidate definitions and external evidence."""
import csv
import json
from pathlib import Path

from geometry_audit import parameter_rows
from elastic_candidate import E_DESIGN
from r_candidate import R_DESIGN
from parameter_review import ROOT


def write(root,name,rows):
    with (root/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def registry():
    records = [
      ("USD-G","ASSET_DIRECT","EXTRACTED","79 representative assets","frozen six joint frame pairs, axes, limits, stage scale, flange reference","m, rad after conversion","asset constants","../geu_v5/evidence/usd_snapshot.json.gz","usd.axes, fixed, flange_refs; asset SHA checked against server","original/asset","8 flange datums provisional; nominal CAD describes geometry"),
      ("MESH","ASSET_DIRECT","EXTRACTED","79","body-local rest-pose vertex bounds, mesh counts and frame scale","m","deterministic","usd_geometry_drive.jsonl.gz","bodies, openusd_version and verified_layers; extract_geometry_drives.py","original/asset","axis-aligned box midpoint is distinct from a mass centroid"),
      ("MASS","ASSET_DIRECT","EXTRACTED","79, see per-body decisions","mass, centerOfMass, principalAxes and diagonalInertia","kg; m; kg m²","asset constants","usd_physical_attributes.jsonl.gz","bodies contains authored stage values, stage units and SI tensor when both eigenvalues and principal frame available","original/asset","null remains unknown; valid scalar properties alone do not establish moving attachment"),
      ("TOPO","ASSET_DERIVED","DERIVED","79","rigid ownership, fixed satellites and conservative self gravity terms","kg; m; N m","deterministic","../geu_v5_1/gravity_mass_audit.csv","fixed topology and body decisions, geu_v5.mass.inspect_mass","derived from original","unresolved accessory state blocks affected models"),
      ("DRIVE","ASSET_DIRECT","EXTRACTED","79","authored drive stiffness/damping/type/maxForce and other joint attributes","native USD","asset constants","usd_geometry_drive.jsonl.gz","drives list; physical_attributes also scans authored custom attribute names","original/asset","Drive target tracking and mimic damping are distinct from structural compliance"),
      ("PAY-SUP","EXTERNAL_REFERENCE","EXTRACTED","39 missing historical scalar ratings","37 matched manufacturer scalar ratings; two variants unresolved","kg","fixed conditional test load","payload_reference_supplement.csv","each row records exact URL, model suffix, table or section, constraint and FK","B for 37 matched scalar ratings only","not an approved load envelope"),
      ("DRIVE-API","EXTERNAL_REFERENCE","EXTRACTED","USD joint drive","target-position and target-velocity drive semantics","schema","method only","https://openusd.org/release/api/class_usd_physics_drive_a_p_i.html","Detailed Description; GetStiffnessAttr and GetDampingAttr","primary/schema","cannot identify static joint stiffness"),
      ("G-L","ASSET_DERIVED","DERIVED","79","seven local gauges and chain reach upper bound; 78 sampled reach lower estimates","m","deterministic","asset_measurement_summary.csv","geometry_scales and local_scale_sources; 2048 legal joint-window samples","derived from original","sampled radius does not certify maximum reach, clearance or collision"),
      ("G-Z","SYNTHETIC_DESIGN","SYNTHETIC_PROPOSED","shared","30 independent standardized truncated normals; symmetric cutoff 2.5; alpha and beta per scenario","1; rad","per installation","geometry.py","physical_scales, sample_z; geometry_scale_report.md","virtual design","no cross-install manufacturing tolerance population available"),
      ("E-T","ASSET_DERIVED","DERIVED","per representative conditional on input evidence","gravity-moment upper bound incl fixture tool and maximum test load","N m","deterministic","elastic_precheck_79.csv","self-plus-tool intercept and slope per kg; elastic_candidate.torque_envelope","derived + scoped test load","requires stage mass/topology and scalar rating for fully specified loaded value"),
      ("E-K","SYNTHETIC_DESIGN","SYNTHETIC_PROPOSED","shared law, per-axis derived scale","angle budget, common and local bounded logarithmic stiffness offsets","rad; 1; N m/rad","per installation","elastic_candidate.py","E_DESIGN, stiffness; elastic_solver_metrics.csv","virtual design","verified response on three models; engineering distribution only"),
      ("E-CAL","EXTERNAL_REFERENCE","EXTRACTED","R-2000iC/165F study","robot-specific stiffness identification procedure","method","method only","https://doi.org/10.1016/j.rcim.2021.102276","v5.1 reviewed abstract and two-stage compliance identification","research/method","no matched production covariance nor evidence of population transfer"),
      ("PAY","EXTERNAL_REFERENCE","EXTRACTED","per model as recorded","scalar wrist payload and selected wrist limits","kg; N m","fixed in bounded studies","../geu_v5_1/parameter_evidence.csv","manufacturer records; installation.LOAD_SCREEN","model-matched where documented","scalar does not supply a six-axis dynamic envelope"),
      ("TOOL","SYNTHETIC_DESIGN","SYNTHETIC_PROPOSED","bounded numerical cases","0.25 kg extra tool, flange CoM [0.01,-0.01,0.035] m; 6 existing load fractions and offsets","kg; m","fixed tool; per condition payload","../geu_v5/geu_v5/installation.py","LOADS, LOAD_COM and TOOL_FIXTURE; no extra native body counted","D fixture","no serial-number-specific installed tool measurement"),
      ("R-KERNEL","EXTERNAL_REFERENCE","EXTRACTED","all","Matérn 3/2 and separable covariance method","1","method only","https://gaussianprocess.org/gpml/chapters/RW4.pdf","Rasmussen & Williams ch.4, eqs.4.14–4.17","primary/method","no physical length or amplitude supplied"),
      ("R-LAW","SYNTHETIC_DESIGN","SYNTHETIC_PROPOSED","one law shared by 79","shared ARD, six marginal scales, C, zero mean, independent sweeps, load invariance","normalized q; mm; rad","global scenario; field per installation and sweep","r_candidate.py","R_DESIGN plus ard_axis_metrics.csv and interpolation_metrics.csv","virtual design","target hardware cross-correlations and directional variograms unknown"),
      ("RP-UR","EXTERNAL_REFERENCE","EXTRACTED","UR5e","±0.03 pose repeatability per ISO 9283","mm","summary statistic, no distribution","https://www.universal-robots.com/manuals/EN/TechSheets/UR5e_techsheet_pdf_online/UR5e_techsheet_en.pdf","UR5e Technical Specification, Movement, pose repeatability row","B for quoted rating","no conversion to per-axis R standard deviation or attitude variance"),
      ("RP-M","EXTERNAL_REFERENCE","EXTRACTED","M-710iC/50","±0.03 repeatability","mm","summary statistic","https://www.fanuc.eu/~/media/files/pdf/products/robots/robots-datasheets-en/m-710ic/datasheet%20m-710ic-50.pdf?la=en","M-710iC/50 spec table, Repeatability (mm)","B for quoted rating","no six-dimensional samples, no variogram"),
      ("RP-R","EXTERNAL_REFERENCE","EXTRACTED","R-2000iC/165F","±0.05 repeatability","mm","summary statistic","https://www.fanuc.eu/~/media/files/pdf/products/robots/robots-datasheets-en/r-2000ic/datasheet%20r-2000ic-165f.pdf?la=en","R-2000iC/165F spec table, Repeatability (mm)","B for quoted rating","no six-dimensional samples, no variogram"),
      ("PROJECT-R","MISSING","MISSING","4 historical robot setups","aligned non-identical repeat sweeps with independently observed orientation and loads","mm; rad","unavailable","../geu_v5_1/parameter_evidence.csv","historical project metrology row; local audit of 2343 distinct XYZ observations","missing for this inference","historic blended XYZ cannot calibrate this field; test records excluded from fitting"),
      ("FIXTURE","SYNTHETIC_DESIGN","EXTRACTED","v5.2 regression only","legacy fixed G scales + base/zero, 500 M g reach times joint multipliers, historical R fixture","mixed","D fixture","../geu_v5_2/r_fixture.json","r_fixture.json and ../geu_v5/geu_v5/installation.py","D","historical comparison, never promoted"),
    ]
    keys="id type status applicability value unit distribution source location quality limitation".split()
    return [dict(zip(keys,r,strict=True),production_admission="none") for r in records]


def inventory():
    rows=[]
    def add(id_,source,name,definition,meaning,unit,frame,level,asset,method,current,proposed,dist,correlation,evidence,
            kind="SYNTHETIC_DESIGN",status="SYNTHETIC_PROPOSED"):
        rows.append(dict(id=id_,source=source,name=name,definition=definition,physical_meaning=meaning,unit=unit,
          frame=frame,sampling_level=level,asset_availability=asset,extraction_measurement_method=method,
          v52_value=current,candidate_range_or_value=proposed,distribution=dist,correlation=correlation,
          evidence_ids=evidence,source_type=kind,status=status,confidence=("virtual design only" if kind=="SYNTHETIC_DESIGN" else "see scoped source"),
          production_state="BLOCKED"))
    for row in parameter_rows():
        add(f"G{row['index_1']:02}","G",row["name"],row["math"],row["physical_effect"],row["unit"],row["transform"],
            "installation","nominal insertion frame available; tolerance unavailable","geometry_scales plus perturb_scaled",
            row["previous_fixture_sigma"],row["proposed_sigma"]+"; "+row["proposed_factor"],
            "standardized truncnormal(-2.5,2.5)", "I30","USD-G/G-L/G-Z")
    for j in range(6):
        add(f"E{j+1:02}","E",f"K{j+1}", "T_j/d_ref * exp(a+h_j); compliance = 1/K", "restoring torque per joint deflection",
            "N m/rad; inverse rad/(N m)","joint local rotation","installation","mechanical stiffness missing",
            "sum distal gravity moment bounds; see elastic_precheck_79","500*M*g*reach*c_j*exp(N(0,.1²))",
            "[1/1.4,1.4]*T_j/d_ref; d_ref in {.003,.001,.0003} rad",
            "bounded shared + local uniform log factors","shared a across all 6 joints","E-T/E-K/TOPO/TOOL/PAY-SUP")
    for i,length in enumerate(R_DESIGN["normalized_ard_mid"]):
        add(f"RL{i+1}","R",f"ell_{i+1}","length in scaled kernel distance","correlation decay on axis",
            "normalized joint coordinate","joint input","global scenario","no empirical length",
            "axis-specific normalized synthetic length; periodic chord where verified","legacy r_fixture.json",
            str([.5*length,length,1.5*length]),"scenario constant","same six-vector for all 79","R-LAW/R-KERNEL")
    for i in range(6):
        trans=i<3
        add(f"RS{i+1}","R","sigma_"+("XYZxyz"[i]),"sqrt(Sigma[ii])","marginal standard deviation",
            "mm" if trans else "rad","spatial SE(3) tangent","global scenario","no matched repeat data",
            "shared virtual noise design, see independent manufacturer statistics","sqrt(diag(fixture.covariance))",
            str(list(R_DESIGN["translation_std_mm" if trans else "rotation_std_rad"].values())),
            "marginal N(0,sigma²)","C=I or C_offdiag=.2","R-LAW/RP-UR/RP-M/RP-R")
    for i in range(6):
        for j in range(i,6):
            add(f"RC{i+1}{j+1}","R",f"Sigma[{i+1},{j+1}]","sigma_i*C_ij*sigma_j",
               "output covariance (one of 21 unique entries)","mm²" if j<3 else "rad²" if i>=3 else "mm rad",
               "spatial tangent","global scenario","empirical tensor missing","D C D; scalar C entries bound to shared templates",
               "r_fixture.json", "Cii=1" if i==j else "Cij=0 or .2","Gaussian field covariance",
               "symmetric PSD by construction","R-LAW/R-KERNEL")
    for ID,source,name,definition,meaning,unit,frame,level,avail,method,old,new,dist,corr,ev,kind,status in (
        ("GG","G","nominal chain and local gauges","base, six joint frames and flange","S_r dimensional factors","m, unit axes","base at home and joint-local","representative","79 frozen roots","segment norms and owned mesh bounds","absolute G fixture","79 x 7 local gauges","fixed","linked by chain","USD-G/G-L/MESH","ASSET_DERIVED","DERIVED"),
        ("EM","E","motion mass and CoM","fixed-body first moments","gravitational generalized force","kg; m","owner-body frames","representative","asset-dependent","ownership traversal","v5.1 audited masses","per asset","fixed","per body","MASS/TOPO","ASSET_DIRECT","EXTRACTED"),
        ("EI","E","inertia tensor","Q diag(I) Qᵀ","dynamic rigid body properties","kg m²","body frame at CoM","representative","partial","authored eigensystem converted to SI","snapshot","see per-body records","fixed","symmetric","MASS","ASSET_DERIVED","DERIVED"),
        ("ED","E","USD drive","drive stiffness and damping","controller servo","native USD","joint schema","representative","authored","inspect attribute names","unused in E","audit only","fixed","not inferred","DRIVE/DRIVE-API","ASSET_DIRECT","EXTRACTED"),
        ("ET","E","tool and load fixture","point masses and their locations","gravity","kg; m","flange-local","installation / load","partial","v5.1 fixed-tool once","see installation.py","same bounded tool & 6 loads","fixed schedule","common across q","PAY/PAY-SUP/TOOL","SYNTHETIC_DESIGN","SYNTHETIC_PROPOSED"),
        ("RK","R","kernel and mean","(1+sqrt(3)d) exp(-sqrt(3)d)","mean-square once differentiable Gaussian field","1","normalized q","global","functional assumption","shared kernel; zero mean ensemble","matern32 fixture","matern32, nu=1.5, mean 0","GP","separable space-output","R-LAW/R-KERNEL","SYNTHETIC_DESIGN","SYNTHETIC_PROPOSED"),
        ("RR","R","sweep and load sharing","one full draw per sweep; same value across six loads","arrival field realization","mm; rad","spatial tangent","installation × repeat","design only","sample full grid before slicing","same","3 independent draws, 6 loads shared","independent conditional on law","within sweep kernel","R-LAW","SYNTHETIC_DESIGN","SYNTHETIC_PROPOSED"),
        ("RM","R","physical repeat sweeps","aligned 6D metrology vs q","empirical amplitude and length calibration","mm; rad","registered measurement frame","real experiment","unavailable","collect synchronized held-out sweeps","null","pending measurement","unknown","unknown","PROJECT-R","MISSING","MISSING"),
    ):
        add(ID,source,name,definition,meaning,unit,frame,level,avail,method,old,new,dist,corr,ev,kind,status)
    return rows


def main(root):
    data=inventory()
    write(root,"parameter_inventory.csv",data)
    write(root,"parameter_evidence_registry.csv",registry())
    write(root,"parameter_distribution_candidates.csv",[
       {k:r[k] for k in ("id","source","name","candidate_range_or_value","unit","sampling_level",
                          "distribution","correlation","source_type","status","evidence_ids","production_state")}
       for r in data if r["status"]=="SYNTHETIC_PROPOSED"])


if __name__=="__main__":
    main(ROOT)

