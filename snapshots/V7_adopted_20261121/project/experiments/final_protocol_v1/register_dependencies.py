from pathlib import Path
p=Path("experiments/final_protocol_v1/select_model.py")
s=p.read_text().replace('ROOT/"experiments"/"v001"/"virtual_metrics.py",','ROOT/"experiments"/"v001"/"virtual_metrics.py",ROOT/"experiments"/"v001"/"baselines.py",\n           ROOT/"experiments"/"v001"/"e2_effects.py",ROOT/"production"/"e2_paired.py",')
anchor='    if set(ref)!=set(ROBOTS):'
add='''    matched=load(ROOT/"evaluation"/"v009"/"selection_references.json")
    for robot,value in ref.items():
        history=matched["historical_reference"][robot]
        if abs(history["working_110pct_marker_mm"]-value["historical_limit"])>1e-10:
            raise ValueError("Historical reference differs from traced first-paper table")
        single=[r for r in matched["baseline_records"] if r["robot"]==robot and r["budget"]==64]
        if {r["support_seed"] for r in single}!=set(SEEDS):raise ValueError("Incomplete matched GTPN")
        value["matched_single"]=stats.mean(r["macro_mae_mm"] for r in single)
        value["historical_macro"]=history["macro_mean_mm"]
'''
s=s.replace(anchor,add+anchor)
a='    data=[json.loads(l) for l in real.read_text().splitlines()]'
s=s.replace(a,'''    coverage=load(ROOT/"evaluation"/"v009"/"candidate_development_coverage.json")["verified"].get(name)
    if coverage is None:return {"run":name,"status":"incomplete real development"}
    if coverage["metrics_sha256"]!=digest(real) or coverage["n_unique_cells"]!=80:
        raise ValueError("Unverified real development metrics")
'''+a)
s=s.replace('x<=1.1*ref[r]["matched_ensemble"]','x<=1.1*min(ref[r]["matched_ensemble"],ref[r]["matched_single"])')
s=s.replace('    protocol={"run":chosen', '''    stage=chosen.rsplit("_v",1)[0]
    baselines={f"set_{method}":f"{stage}_set_{method}_s17" for method in ("total","parts")}
    main_cfg=load(run/"config.json")
    proofs={label:verify_completed(ROOT/"runs"/n) for label,n in baselines.items()}
    for label,n in baselines.items():
        cfg=load(ROOT/"runs"/n/"config.json")
        if cfg["cohort_sha256"]!=main_cfg["cohort_sha256"] or cfg["arguments"]["steps"]!=main_cfg["arguments"]["steps"] or cfg["arguments"]["queries"]!=main_cfg["arguments"]["queries"]:
            raise ValueError("Control training budget or physical dataset differs")
    protocol={"matched_baselines":baselines,"baseline_audits":proofs,"run":chosen''')
s=s.replace('"comparison_sha256":digest(table),','"comparison_sha256":digest(table),"paper_reference_sha256":digest(ROOT/"evaluation"/"v009"/"selection_references.json"),')
p.write_text(s)
p=Path("experiments/final_protocol_v1/score_scenes.py")
s=p.read_text().replace('            for method,m in r["methods"].items():','''            methods=dict(r["methods"])
            if "set_total" in methods:
                methods["candidate_matched"]=methods["candidate"]
            for method,m in methods.items():''').replace('control=ids;out=HERE/"rehearsal"','control=ids;out=HERE/"rehearsal_002"')
p.write_text(s)
p=Path("experiments/v001/e2_effects.py");s=p.read_text()
s=s.replace("from e2_paired import load_paired_tasks","from e2_paired import load_paired_tasks\nfrom inference.observability import certify")
s=s.replace('PRODUCTION/"e2_paired.py",PRODUCTION/"fast_scene.py"','ROOT/"inference"/"observability.py",PRODUCTION/"e2_paired.py",PRODUCTION/"fast_scene.py"')
s=s.replace('                                pred1=', '                                pred1=')  # Predicted response tensors stay unchanged.
a='                                delta=truth1-truth0;error=(pred1-pred0)-delta'
assert s.count(a)==1
s=s.replace(a,'                                pred,_=certify(task["inputs"],pred,paired=hasattr(net,"paired_load"))\n'+a)
p.write_text(s)

