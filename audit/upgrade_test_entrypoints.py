"""Migrate held-out evaluation entry points; original scorers kept for reading old exploratory runs."""
from pathlib import Path
import shutil
root=Path.cwd()
def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError(old)
    return text.replace(old,new)

for directory in (Path("experiments/v001"),Path("experiments/brand_sweep_v2/protocol")):
    path=directory/"freeze_virtual.py"
    scorer=directory/"virtual_eval.py"
    for p in (path,scorer):
        dest=Path("audit/historical_sources")/(directory.parent.name+"_"+directory.name+"_"+p.name)
        if dest.exists():raise FileExistsError(dest)
        shutil.copy2(p,dest)
    s=path.read_text().replace("from cohort import digest, put","""import sys
from cohort import ROOT, digest, put, stratified
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed
from audit.test_population import test_population""")
    default='ROOT/"manifests"/"strict_stage2_pool.json"' if directory.name=="protocol" else "None"
    s=replace_once(s,'    a=p.parse_args()', '    p.add_argument("--exclude-test-parents-cohort",type=Path,default='+default+')\n    a=p.parse_args()')
    s=replace_once(s,'    code=a.checkpoint.parent/"code"', '''    evidence=verify_completed(a.checkpoint.parent)
    if evidence["weights_sha256"].get(a.checkpoint.name)!=digest(a.checkpoint):
        raise ValueError("Unregistered checkpoint")
    population=test_population(state,a.exclude_test_parents_cohort,a.max_scenes,stratified)
    code=a.checkpoint.parent/"code"''')
    s=replace_once(s,'"output":str(a.output.resolve()),"settings":settings,','"output":str(a.output.resolve()),"settings":settings,"audit":evidence,"population":population,')
    path.write_text(s)
    s=scorer.read_text()
    s=replace_once(s,'from fast_scene import load_scene','''from fast_scene import load_scene
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed
from audit.test_population import test_population''')
    s=replace_once(s,'    if args.split=="test":','''    population=None
    if args.split=="test":''')
    s=replace_once(s,'        if freeze["output"]', '''        if verify_completed(args.checkpoint.parent)!=freeze["audit"]:
            raise ValueError("Training proof changed after registration")
        pop=freeze["population"]
        exclude=Path(pop["excluded_cohort"]) if pop["excluded_cohort"] else None
        population=test_population(json.loads(args.cohort.read_bytes()),exclude,args.max_scenes,stratified)
        if pop!=population:
            raise ValueError("Registered outer-test installation list changed")
        cfg["population"]=population
        if freeze["output"]''')
    s=replace_once(s,'names=stratified(entries,args.split,args.max_scenes,4219)','names=population["evaluated_ids"] if population is not None else stratified(entries,args.split,args.max_scenes,4219)')
    scorer.write_text(s)

