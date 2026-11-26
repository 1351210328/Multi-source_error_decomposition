"""Independently recompute source metrics from a completed, frozen simulation panel."""
import argparse
import collections
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = ROOT / "experiments/final_protocol_v1"
SOURCES = ("installation", "joint", "payload", "unknown")
FRAMES = ("scene", "actual_base")
PROFILES = ("position_only", "full")
CELLS = tuple(itertools.product(FRAMES, PROFILES))
FIELDS = ("error_position_rmse_mm", "truth_position_rms_mm",
          "error_rotvec_rmse_deg", "truth_rotvec_rms_deg")
TOTAL_FIELDS = ("position_vector_rmse_mm", "orientation_geodesic_rmse_deg")
BASELINES = ("set_parts", "physical", "physical_gp", "zero")
NO_PARTS = ("set_total", "gp", "robust_geometry")

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def digest(path):
    return sha(path.read_bytes())

def read(path):
    return json.loads(path.read_bytes())

def check(condition, message):
    if not condition:
        raise ValueError(message)

def close(actual, expected, label):
    check(math.isclose(actual, expected, abs_tol=2e-12, rel_tol=2e-10),
          f"Metric reconciliation failed {label}: {actual} / {expected}")

def mean(vectors):
    return tuple(statistics.fmean(c) for c in zip(*vectors, strict=True))

def fields(obj, names):
    result = tuple(float(obj[k]) for k in names)
    check(all(math.isfinite(v) and v >= 0 for v in result), "Non-finite/negative RMS")
    return result

def setup(directory, rehearsal):
    # This is the first file opened in the results directory.
    done = read(directory / "finished.json")
    check(digest(directory / "summary.json") == done["summary_sha256"], "Fresh summary digest")
    check(digest(directory / "summary_all_planned.json") == done["all_planned_summary_sha256"], "Full summary digest")
    p = read(directory / "protocol.json")
    fresh, controls = p["fresh_ids"], p["control_ids"]
    check(set(controls) <= set(fresh) <= set(p["ids"]), "Invalid cohort nesting")
    check(len(set(fresh)) == len(fresh) == done["fresh_installations"], "Repeated parent")
    check(len(set(p["ids"])) == len(p["ids"]) == done["all_planned_installations"], "Full membership")
    if rehearsal:
        check(p["split"] == "development", "Development inputs only for rehearsal")
        cohort = ROOT / "experiments/scale_plan_v1/strict_growth_1200/physical_cohort.json"
        seeds = {17}
        queries = 5
    else:
        selected = read(PROTOCOL / "selected.json")
        spec = selected["virtual_test"]
        check(p["split"] == "test" and p["candidate"] == selected["run"], "Frozen candidate")
        check(fresh == spec["evaluated_ids"] and p["ids"] == spec["all_planned_test_ids"], "Selected IDs")
        check(controls == fresh[:selected["paired_support_scenes"]], "Matched panel membership")
        check((len(fresh), len(controls), len(p["ids"])) == (175, 80, 427), "Frozen denominators")
        check(p["baseline_runs"] == selected["matched_baselines"], "Baseline weights")
        cohort = Path(spec["manifest"])
        check(digest(cohort) == spec["manifest_sha256"], "Physical cohort hash")
        std = ROOT / "production/strict_v1/freeze_audit_v1/standard4300.jsonl"
        check(digest(std) == spec["physical_freeze_sha256"], "Physical standard release hash")
        seeds = set(selected["seeds"])
        queries = selected["queries"]
    entries = read(cohort)["entries"]
    check(all(entries[s]["split"] == p["split"] for s in fresh), "Wrong split")
    check(len({entries[s]["parent_fixed_scene_id"] for s in fresh}) == len(fresh), "Duplicate physical parent")
    return done, p, entries, seeds, queries

def table(path, rows):
    check(bool(rows), "Empty output table")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)

def calculate(directory, rehearsal):
    done, protocol, entries, seeds, queries = setup(directory, rehearsal)
    official = read(directory / "summary.json")["groups"]
    ids = protocol["fresh_ids"]
    controls = set(protocol["control_ids"])
    scene_vectors = {}
    totals = {}
    files = {}
    available = collections.defaultdict(set)
    by_scene = []
    for sid in ids:
        path = directory / (sid + ".jsonl")
        raw = path.read_bytes()
        seal = read(directory / (sid + ".receipt.json"))
        check(sha(raw) == seal["sha256"], "Changed installation score file "+sid)
        files[sid] = {"score_sha256":seal["sha256"], "cases":seal["cases"],
                      "model":entries[sid]["model"], "parent_fixed_scene_id":entries[sid]["parent_fixed_scene_id"]}
        lines = raw.splitlines()
        check(len(lines) == seal["cases"], "Installation case count")
        local_parts = collections.defaultdict(list)
        local_totals = collections.defaultdict(list)
        used = set()
        for line in lines:
            row = json.loads(line)
            if row["layout"] != "distinct_poses" or row["budget"] != 64 or row["profile"] not in PROFILES:
                continue
            cell = (row["frame"], row["profile"])
            unique = cell + (row["seed"],)
            check(cell in CELLS and row["seed"] in seeds and unique not in used, "Duplicate/unregistered cell")
            check(row["scene"] == sid and row["query_records"] == queries and row["support_records"] == 64,
                  "Unexpected task identity or sampling budget")
            used.add(unique)
            observed = row["methods"]
            check(("set_total" in observed) == (sid in controls), "Candidate/control alignment")
            required = {"candidate"}
            if sid in controls:
                required.update(BASELINES)
                required.update(NO_PARTS)
                if rehearsal:
                    required.discard("set_parts")
            check(set(observed) == required, "Unexpected method roster")
            truth = observed["candidate"]["sources"]
            for method, score in observed.items():
                local_totals[cell+(method,)].append(fields(score,TOTAL_FIELDS))
                check(bool(score.get("sources")) == (method not in NO_PARTS), "Source-output capability differs")
                if not score.get("sources"):
                    continue
                check(set(score["sources"]) == set(SOURCES), "Incomplete source tuple")
                available[method].update(score["sources"])
                for source in SOURCES:
                    vector = fields(score["sources"][source],FIELDS)
                    close(vector[1],truth[source][FIELDS[1]],"per-case position truth")
                    close(vector[3],truth[source][FIELDS[3]],"per-case rotation truth")
                    if source == "unknown":
                        check(vector[3] < 1e-10,"Unknown rotation generator condition")
                    if method == "zero":
                        close(vector[0],vector[1],"Zero baseline position identity")
                        close(vector[2],vector[3],"Zero baseline rotation identity")
                    local_parts[cell+(method,source)].append(vector)
        check(used == {(a,b,s) for a,b in CELLS for s in seeds}, "Incomplete draws")
        for key, values in local_parts.items():
            check(len(values) == len(seeds),"Incomplete source/cell")
            result = mean(values)
            scene_vectors[(sid,)+key] = result
            frame, profile, method, source = key
            by_scene.append(dict(physical_id=sid,parent_fixed_scene_id=entries[sid]["parent_fixed_scene_id"],
                model=entries[sid]["model"],matched_control=int(sid in controls),frame=frame,profile=profile,
                method=method,source=source,support_seeds=len(seeds),**dict(zip(FIELDS,result))))
        for key,values in local_totals.items():
            totals[(sid,)+key] = mean(values)

    def aggregate(lookup, panel, key, official_method, names, source=None):
        by_model = collections.defaultdict(list)
        for sid in panel:
            by_model[entries[sid]["model"]].append(lookup[(sid,)+key])
        models = {k:mean(vs) for k,vs in by_model.items()}
        macro = mean(list(models.values()))
        frame,profile=key[:2]
        group=official["|".join((official_method,"distinct_poses",frame,profile,"64"))]
        check(group["installations"] == len(panel) and set(group["by_model"]) == set(models),"Official metric membership")
        for index,k in enumerate(names):
            field=source+"."+k if source else k
            close(macro[index],group["model_macro"][field],"official macro "+field)
            for model,value in models.items():
                close(value[index],group["by_model"][model][field],"official model "+field)
        return macro,models

    primary=[]; paired=[]; paired_models=[]; output_totals=[]
    for frame,profile in CELLS:
        for source in SOURCES:
            cell=(frame,profile)
            main,types=aggregate(scene_vectors,ids,cell+("candidate",source),"candidate",FIELDS,source)
            primary.append(dict(frame=frame,profile=profile,source=source,installations=len(ids),models=len(types),
                                **dict(zip(FIELDS,main))))
            cm,by=aggregate(scene_vectors,controls,cell+("candidate",source),"candidate_matched",FIELDS,source)
            for method in BASELINES:
                if rehearsal and method=="set_parts":continue
                base,mby=aggregate(scene_vectors,controls,cell+(method,source),method,FIELDS,source)
                for metric,i in (("position_mm",0),("orientation_deg",2)):
                    differences=[]
                    for model in sorted(by):
                        subset = [s for s in controls if entries[s]["model"]==model]
                        diff = statistics.fmean(scene_vectors[(s,frame,profile,"candidate",source)][i]
                                                -scene_vectors[(s,frame,profile,method,source)][i] for s in subset)
                        close(diff,by[model][i]-mby[model][i],"paired model difference")
                        differences.append(diff)
                        paired_models.append(dict(frame=frame,profile=profile,source=source,metric=metric,
                            baseline=method,model=model,installations=len(subset),candidate=by[model][i],
                            baseline_error=mby[model][i],candidate_minus_baseline=diff))
                    delta=statistics.fmean(differences)
                    close(delta,cm[i]-base[i],"paired macro difference")
                    band=1e-10
                    paired.append(dict(frame=frame,profile=profile,source=source,metric=metric,baseline=method,
                        installations=len(controls),models=len(differences),candidate_matched=cm[i],baseline_error=base[i],
                        candidate_minus_baseline=delta,median_model_difference=statistics.median(differences),
                        candidate_lower_models=sum(d < -band for d in differences),
                        numerically_tied_models=sum(abs(d)<=band for d in differences),
                        candidate_higher_models=sum(d > band for d in differences)))
        for method in ["candidate",*BASELINES,*NO_PARTS]:
            if rehearsal and method=="set_parts":continue
            official_method="candidate_matched" if method=="candidate" else method
            v,models=aggregate(totals,controls,(frame,profile,method),official_method,TOTAL_FIELDS)
            output_totals.append(dict(frame=frame,profile=profile,method=official_method,
                provides_sources=int(method not in NO_PARTS),installations=len(controls),models=len(models),
                **dict(zip(TOTAL_FIELDS,v))))
    return done,protocol,files,primary,paired,paired_models,output_totals,by_scene

def display(v):
    if v == 0:
        return "0"
    if abs(v) < .0001:
        return f"{v:.2e}"
    return f"{v:.4f}".rstrip("0").rstrip(".")

def render(protocol, primary, paired, control_totals):
    frame={"scene":"工作站","actual_base":"实际基座"}
    profile={"position_only":"仅位置观测","full":"完整信息"}
    source={"installation":"安装","joint":"关节偏置","payload":"负载","unknown":"未知场"}
    methods=list(dict.fromkeys(r["baseline"] for r in paired))
    labels={"set_parts":"集合分量网络","physical":"物理拟合","physical_gp":"物理＋核","zero":"零预测"}
    n,m=primary[0]["installations"],primary[0]["models"]
    k,t=paired[0]["installations"],paired[0]["models"]
    report=["# 独立核对逐来源预测成绩","",
        f"候选权重为 {protocol['candidate']}。主确认集有 {n} 个新安装、{m} 个型号，对照集是其中预先指定的 {k} 个安装、{t} 个型号。下列结果均使用 64 条支持记录及分散姿态布局。仅位置观测配置仍提供目标姿态；完整信息配置提供模拟器能够公开的安装、关节、负载参数与支持端姿态。","",
        "正式评分逐次抽样保存查询向量 RMS。本复核从这些逐任务数值重算安装内的种子平均、型号内的安装平均及型号等权总平均，并逐项核对官方型号表。姿态分量以同一切空间旋转向量的误差度量，单位为度。","",
        f"## {n} 个新安装的分量量级与误差","",
        "| 坐标系 | 支持信息 | 来源 | 位置真值 RMS（mm） | 位置预测 RMSE（mm） | 姿态真值 RMS（°） | 姿态预测 RMSE（°） |",
        "|---|---|---|---:|---:|---:|---:|"]
    for r in primary:
        report.append("| "+" | ".join([frame[r["frame"]],profile[r["profile"]],source[r["source"]],
            *[display(r[k]) for k in (FIELDS[1],FIELDS[0],FIELDS[3],FIELDS[2])]])+" |")
    report.extend(["",f"## {k} 个共同安装的同型号配对差","",
        "每格依次列位置差（mm）与姿态差（°）。差值为候选误差减对照误差，负数表示候选的误差较小。每种方法使用同一安装、坐标、支持种子和查询任务。","",
        "| 坐标系 | 支持信息 | 来源 | "+" | ".join(labels[x] for x in methods)+" |",
        "|---|---|---|"+"---:|"*len(methods)])
    diffs={(r["frame"],r["profile"],r["source"],r["baseline"],r["metric"]):r["candidate_minus_baseline"] for r in paired}
    for r in primary:
        tags=(r["frame"],r["profile"],r["source"])
        values=[display(diffs[tags+(m,"position_mm")])+" / "+display(diffs[tags+(m,"orientation_deg")]) for m in methods]
        report.append("| "+" | ".join([frame[tags[0]],profile[tags[1]],source[tags[2]],*values])+" |")
    # Low source amplitude makes ratios unstable. Keep absolute differences and identify the dominant positional source.
    report.extend(["","## 解释范围","",
        "完整信息的三个已知来源分量使用公开的模拟真参数，其成绩衡量给定参数后的前向推算。仅位置观测的分量误差另行反映信息缺失下的估计表现。未知场在生成器中的姿态贡献恒为零，实际基座标签的非零尾数是浮点舍入。其姿态预测误差表示对零真值的偏离。实际基座系会消去刚性安装直接造成的位姿差，安装分量仍可含安装方向与重力响应、未知场坐标转换的交互。关节零偏与安装旋转在部分观测条件下可以相互混淆。真值量级很小时，表中保留绝对差。","",
        "物理拟合和物理＋核输出四项，纯物理拟合的未知残差按其模型结构取零。零预测的四项均取零。集合总量网络、纯核回归和稳健几何只输出总量；其同安装总量成绩列入 matched_totals.csv。这些数据评价受控仿真的逐项预测。现有实机数据缺少逐来源真值，实机来源准确性仍需独立观测。","",
        "主表数值见 primary_sources.csv。matched_sources.csv 同时列出候选、对照、成对差和按型号计的胜／平／负数。matched_by_model.csv 给出每个型号的差值和安装数，source_by_installation.csv 保留每个安装、方法与来源的种子平均值。provenance.json 记录权重、成员、成绩文件指纹与聚合口径。"])
    return "\n".join(report)+"\n"

def run(rehearsal):
    directory = PROTOCOL / ("rehearsal_005" if rehearsal else "locked_simulation")
    result = calculate(directory,rehearsal)
    done,protocol,files,primary,paired,permodel,totals,byscene=result
    if rehearsal:
        print("Development rehearsal reconciled",len(files),"installations",len(primary),"source cells",len(paired),"matched metric cells",flush=True)
        return
    selected=read(PROTOCOL/"selected.json")
    outputs={"primary_sources.csv":primary,"matched_sources.csv":paired,"matched_by_model.csv":permodel,
             "matched_totals.csv":totals,"source_by_installation.csv":byscene}
    for name,rows in outputs.items():
        table(HERE/name,rows)
    save(HERE/"README.md",render(protocol,primary,paired,totals))
    refs={"selected":PROTOCOL/"selected.json","scoring_program":PROTOCOL/"score_scenes.py",
          "frozen_protocol":directory/"protocol.json","finished":directory/"finished.json",
          "fresh_summary":directory/"summary.json","all_planned_summary":directory/"summary_all_planned.json",
          "source_metric_definition":ROOT/"experiments/v001/virtual_metrics.py","review":Path(__file__),
          "checkpoint":Path(selected["checkpoint"])}
    lineage=dict(candidate=protocol["candidate"],baselines=protocol["baseline_runs"],fresh_count=len(protocol["fresh_ids"]),
                 matched_count=len(protocol["control_ids"]),matched_installations=protocol["control_ids"],
                 official_completion=done,
                 scope={"support_records":64,"frames":FRAMES,"profiles":PROFILES,"layout":"distinct_poses",
                        "seeds":selected["seeds"],"queries_per_draw":selected["queries"],
                        "order":"query RMS per draw; mean draws, then installations within each model, then equal model weights",
                        "paired_difference":"candidate_matched minus baseline on each same case, then same model hierarchy",
                        "model_count_tie_band_mm_or_deg":1e-10},
                 files={k:{"path":str(p.relative_to(ROOT)),"sha256":digest(p)} for k,p in refs.items()},
                 input_score_files=files,outputs={k:digest(HERE/k) for k in [*outputs,"README.md"]})
    save(HERE/"provenance.json",json.dumps(lineage,indent=2,ensure_ascii=False)+"\n")
    print("Formal component review completed",len(files),len(protocol["control_ids"]),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--rehearse",action="store_true")
    parser.add_argument("--wait",action="store_true")
    args=parser.parse_args()
    if args.wait and args.rehearse:
        parser.error("Use either rehearsal or a formal waiter.")
    if args.wait:
        print("Waiting for locked_simulation/finished.json",flush=True)
        marker=PROTOCOL/"locked_simulation/finished.json"
        while not marker.is_file():
            time.sleep(30)
        for i in range(4):
            try:
                read(marker)
                break
            except json.JSONDecodeError:
                if i==3:raise
                time.sleep(.5)
    run(args.rehearse)
if __name__=="__main__":
    main()
