"""Render the model- and parent-balanced scope of the locked incremental prediction."""
import json
from tools_model import HERE,STAGE
def read(path):return json.loads(path.read_bytes())
dev=read(HERE/"runs/selected_development_strata.json")
blind=read(HERE/"runs/selected_blind_strata.json")
names={"full":"完整","mixed":"混合缺失","position_only":"仅位置"}
keys=[f"{p}/{k}" for p in names for k in (16,64)]
def pair(v):return " / ".join(f"{z:.4f}" for z in v[:2])
def diff(x,y):return [a-b for a,b in zip(x,y)]
lines=["# 冻结模型的来源响应适用范围","",
       "每格为负载来源 / 未知来源的位置干预响应 RMSE，单位毫米。负载受扰动、未知参考变化接近零时，负载列度量响应恢复，未知列度量误分配。每个场景先跨坐标和干预强度汇总，再对机型等权。配对任务中的各姿态、支持种子和重复观测没有当作独立机型。",
       "", "## 开发结果","",
       "| 可见字段 | 支持条数 / 姿态数 | 全量父 | 加学习分配项 | 加学习分配与物理逆解 |",
       "|---|---:|---:|---:|---:|"]
for k in keys:
    p,b=k.split("/")
    vals=[dev[n][k]["payload_unknown_true_unknown_mm"] for n in ("parent","delta4","inverse")]
    lines.append(f"| {names[p]} | {b} / {16 if b=='16' else 32} | "+" | ".join(map(pair,vals))+" |")
lines+=["","每层23个有效柔顺性干预机型。16条支持覆盖16个不同姿态，同一姿态没有两个负载。完整字段在该预算下触发物理逆解的必要条件没有满足，学习分配对已知物理分量的保护也使结果等于父模型。完整64条使用32姿态，证据来自同姿态跨负载的实测总响应。混合缺失或仅位置配置中，逆解因必要字段缺失回退；此时表中收益来自学习分配项。",
        "", "## 独立盲验证","",
        "| 可见字段 | 支持条数 / 姿态数 | 全量父 | 加学习分配项 | 加学习分配与物理逆解 | 学习分配带来的变化 | 再加逆解带来的变化 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
for k in keys:
    s=blind["matched_ablation"][k]
    p,b=k.split("/")
    lines.append(f"| {names[p]} | {b} / {16 if b=='16' else 32} | "+" | ".join(pair(s[v]) for v in ("parent","c_delta4","selected","learned_minus_parent_mm","inverse_minus_learned_mm"))+" |")
effects=read(HERE/"runs/selected_blind_all_sources.json")
lines+=["","每层22个有效柔顺性干预机型。独立评分中该干预的未知真值 RMS 最大值为 "+f"{blind['maximum_flex_unknown_true_rms']:.3g} mm。变化为相邻模型的 RMSE 算术差，负数代表误差下降。完整64条支持的幅度不能直接外推到未知负载、缺失柔顺度或缺少同姿态对照的实机。",
        "","## 同一锁定模型在其他干预下的边界","",
        "| 干预 | 受评来源 | 父响应误差 mm | 首选响应误差 mm | 变化 mm |","|---|---|---:|---:|---:|"]
effects_names={"com":"质心","installation":"安装","unknown":"未知","joint":"关节","coupled":"柔顺性和质心联合","payload":"负载"}
for m,s in (("coupled","payload"),("coupled","unknown"),("com","payload"),("installation","installation"),("installation","unknown"),("joint","joint"),("unknown","payload"),("unknown","unknown")):
    row=next(r for r in effects["rows"] if r["mechanism"]==m and r["source"]==s and r["unit"]=="mm")
    lines.append(f"| {effects_names[m]} | {effects_names[s]} | "+" | ".join(f"{q:.5f}" for q in row["response"])+" |")
lines+=["","纯质心变化、安装变化、未知场变化可以引起不同方向的误分配。与负载相关的未知场本身也能解释同姿态的观测差；观察多个质量有助于消除常量项，剩余的质量相关混杂仍需额外设计或边界条件。各源的绝对值与姿态误差另外保存在 selected_blind_all_sources.json。","",
        "绑定独立结果汇总的 SHA256 为 "+blind["release_sha"]+"。26路比较完成收据的 SHA256 为 "+blind["comparison_release_sha"]+"。"]
(HERE/"LOCKED_RESULTS_AND_LIMITS.md").write_text("\n".join(lines)+"\n")

