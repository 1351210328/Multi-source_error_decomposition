"""Cross-verify the two independent native scorers and release the separate public measured endpoint once."""
import csv
from pathlib import Path
from common import digest,read,write
from methods import STAGE,ROOT

def main():
    sel=STAGE/"selection";locked=sel/"locked.json";choice=read(locked);registry=ROOT/choice["comparison_registry_path"]
    if digest(registry)!=choice["comparison_registry_sha256"]:raise ValueError("Comparison identities changed")
    run=STAGE/"comparison/panels/independent_final";common=read(run/"summary_receipt.json")
    proof=read(run/"finished.json");other=STAGE/"pairs/response_study_v2/blind/finished.json";sep=read(other)
    if not (common["input_receipt"]==digest(run/"finished.json") and set(proof["registered_methods"])==set(read(registry)["methods"]) and sep["selected_weight_sha256"]==choice["checkpoint_sha256"]):raise ValueError("Missing final internal panels")
    if proof["scored_pairs"]!=sep["episodes"] or proof["parents"]!=sep["parents"] or sep["variants"]!=proof["scored_variants"]:raise ValueError("Independent scorers used different physical tasks")
    with (run/"macro.csv").open() as f:rows=list(csv.DictReader(f))
    agreement={}
    for name in ("payload","unknown"):
        for method in ("selected","parent"):
            x=[float(i["model_macro"]) for i in rows if i["subset"]=="mechanism=flex" and i["method"]==method and i["metric"]==name+".response_mm"]
            diff=abs(x[0]-sep["primary"][name][method]) if len(x)==1 else 1.e10
            if diff>1.e-4:raise ValueError("Primary endpoints disagree in independent scoring calculation")
            agreement[name+"_"+method]=diff
    rec=dict(allow_external=True,selection_sha256=digest(locked),comparison_registry_path=choice["comparison_registry_path"],
        comparison_registry_sha256=digest(registry),completed_comparison_sha256=digest(run/"summary_receipt.json"),
        independent_native_source_score_sha256=digest(other),native_maximum_scoring_difference_mm=max(agreement.values()),
        primary_crosschecks=agreement,external_protocol_sha256=digest(STAGE/"external/frozen_protocol.json"))
    target=sel/"external_unlock.json"
    if target.exists() and read(target)!=rec:raise ValueError("New external authorization differs")
    if not target.exists():write(target,rec)
    print("Internal independent study closed; external release ready",agreement,flush=True)
if __name__=="__main__":main()

