"""Summarize each separately trained simulation transfer protocol from its registration and committed outputs."""
from pathlib import Path
import argparse
import csv
import json
import time
ROOT=Path(__file__).resolve().parents[1]
KNOWN=("comau","denso","fanuc","kawasaki","kuka","techman","ur","yaskawa")
PROTOCOLS=("model","family","parameter",*KNOWN)


def load(p):return json.loads(p.read_bytes())


def main(version,wait):
    out=ROOT/"reports"/(version+"_transfer")
    if version=="v009":
        configs={k:ROOT/"experiments"/("brand_sweep_v2" if k in KNOWN else "clean_transfer_v1") for k in PROTOCOLS}
    elif version=="v012":
        configs={k:ROOT/"experiments"/"combined_transfer_v1" for k in PROTOCOLS}
    else:raise ValueError(version)
    rows=[];all_ids={}
    for k,folder in configs.items():
        cert=folder/(k+"_freeze.json")
        while wait and not cert.is_file():time.sleep(30)
        reg=load(cert);dest=Path(reg["output"])
        while wait and not (dest/"finished.json").is_file():time.sleep(30)
        finish=load(dest/"finished.json");pop=reg["population"]
        if load(dest/"evaluated_scene_ids.json")!=pop["evaluated_ids"] or finish["scenes"]!=len(pop["evaluated_ids"]):
            raise ValueError("Unregistered test population")
        all_ids[k]=pop["evaluated_ids"]
        data=load(dest/"summary.json")
        for cell,stat in data["groups"].items():
            frame,profile,budget=cell.split("|")
            v=stat["model_macro"]
            common=dict(protocol=k,frame=frame,profile=profile,budget=int(budget),installations=finish["scenes"],
                        models=len(stat["by_model"]),fresh_pool=pop["eligible_test_installations"],
                        total_mm=v["position_vector_rmse_mm"],reference_mm=v["truth_total_position_rms_mm"],
                        angle_deg=v["orientation_geodesic_rmse_deg"],source_cancellation_mm=v["cancelling_position_error_mm"])
            for key in ("installation","joint","payload","unknown"):
                common[key+"_mm"]=v[key+".error_position_rmse_mm"];common[key+"_deg"]=v[key+".error_rotvec_rmse_deg"]
            rows.append(common)
    out.mkdir(exist_ok=True)
    with (out/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    text=[f"# {version} 跨机型与安装条件泛化","",
          "每个协议独立从头训练一个权重，测试安装的父ID在预测前注册。表中为工作站系、64条仅位置支持记录。位置单位mm，姿态单位°。按支持抽样、安装和型号依次取均值。","",
          "| 留出协议 | 安装数 | 型号数 | 总位置 | 真值量级 | 总姿态 | 安装项 | 关节项 | 负载项 | 未知项 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if (r["frame"],r["profile"],r["budget"])==("scene","position_only",64):
            text.append(f"| {r['protocol']} | {r['installations']} | {r['models']} | {r['total_mm']:.3f} | {r['reference_mm']:.3f} | {r['angle_deg']:.3f} | {r['installation_mm']:.3f} | {r['joint_mm']:.3f} | {r['payload_mm']:.3f} | {r['unknown_mm']:.3f} |")
    text+=["","model 按未见运动学几何组划分，family 按未见结构家族划分，parameter 取高柔顺区间，其余八行分别为未训练品牌。每折只报告一个独立训练初始化，五个支持抽样反映现场观测选择的变化。全部6维误差、另外的预算、信息配置及基座系见 metrics.csv。各协议覆盖的机型数与测试安装数随其物理注册清单变化。"]
    (out/"summary.md").write_text("\n".join(text)+"\n")
    (out/"receipt.json").write_text(json.dumps({"version":version,"protocols":len(all_ids),"evaluated_ids_by_protocol":all_ids},indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--version",choices=("v009","v012"),required=True);p.add_argument("--wait",action="store_true")
    a=p.parse_args();main(a.version,a.wait)
