"""Build the paper-facing record from the independent internal and external receipts."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np
from common import digest,read,write
from methods import STAGE,ROOT

def table(headers,rows):
    return ["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"]+["| "+" | ".join(map(str,row))+" |" for row in rows]+[""]
def mdlink(name,path):return f"[{name}]({path})"
def f(value):return "—" if value is None else f"{float(value):.4f}"
def read_csv(p):
    with p.open() as inp:return list(csv.DictReader(inp))
def main():
    s=STAGE;sel=read(s/"selection/locked.json");reg=read(s/"selection/comparison_registry.json")["methods"]
    controls=read(s/"comparison/controls_done.json")
    ex=s/"external";ext=read(ex/"complete.json");replay=read(s/"selection/replays_complete.json")
    blind=s/"pairs/response_study_v2/blind";ref=read(blind/"finished.json");scores=s/"comparison/panels/independent_final"
    common=read(scores/"summary_receipt.json");allrows=read_csv(scores/"macro.csv")
    point={(x["method"],x["subset"],x["metric"]):float(x["model_macro"]) for x in allrows}
    if not (sel["checkpoint_sha256"]==ref["selected_weight_sha256"]==ext["weights_sha256"]==replay["checkpoint_sha256"]):raise ValueError("Study checkpoints are not identical")
    dev=read(s/"selection/research_champion.json")["champion"];hist=read_csv(s/"pairs/historical_e2/blind/response.csv")
    lines=["# 4300 场景全量模型的逐来源改进与独立验证","",
           f"研究权重为 `{sel['candidate']}`。SHA-256 为 `{sel['checkpoint_sha256']}`。保留来源分配修正前的全量父模型和 839 场景历史里程碑。该模型降低了柔顺性干预下的负载响应误差与未知项误归因，常规工况的部分来源绝对误差增加。","",
           "## 数据与选择","",
           "原始完整仿真语料含 43 个型号、4300 个安装、8,599,705 条仿真观测。原分区为训练 3013 安装（6,024,995 条）、开发 433（865,685 条）、校准 427（853,060 条）、测试 427（855,965 条）。本阶段以实际使用全部训练物理观测的第二轮权重为父。额外物理干预用于来源学习和检验；下列干预侧的行数与普通语料分开计数。每个可用干预有两种坐标系、三种观测可用性和两种支持配置，每个任务每侧评价 24 条匹配查询。训练轮种子 103、211，开发 397，独立测试 719。",""]
    pop=read(s/"pairs/audit/status.json")["roles"]
    lines+=table(["分区","计划 / 通过干预","安装","有原生干预标签的行数"],[[k,f"{v['planned']} / {v['accepted']}",v["verified_unique_parents"],v["native_variant_rows"]] for k,v in pop.items()])
    lines+=["训练 86 个父安装，两个种子合计 4056 对任务。根据开发区误差逐项筛选，通过全量父模型总输出保持、双主要端点均下降及开发四来源平均绝对位置 RMSE 增幅不超过 2% 的规则。冻结权重、独立新安装、公共数据评分器和比较登记。","",
        "[模型数学与训练过程](../model/THEORY_AND_REPRODUCTION.md) · [选择规则](../selection/rule.json) · [全部开发候选](../selection/research_champion.json) · [不可区分物理世界的构造](../pairs/equivalent_rigid_worlds.json)","",
        "## 主要端点","",
        "柔顺性干预下分别计算负载分量和未知分量的变化向量 RMSE。表内单位为 mm。区间按安装及机型配对。",""]
    rows=[]
    for i,k in enumerate(("payload","unknown")):
        rows.append(["开发",k,f(dev["parent"][i]),f(dev["absolute"][i]),f(dev["absolute"][i]-dev["parent"][i]),"开发选择"])
        q=ref["primary"][k];rows.append(["全新盲安装",k,f(q["parent"]),f(q["selected"]),f(q["selected_minus_parent"]),"["+", ".join(map(f,q["paired95"]))+"]"])
        old=next(x for x in hist if (x["mechanism"],x["source"],x["unit"])==("nonlinear_compliance",k,"mm"))
        rows.append(["历史8安装",k,f(old["parent_4300"]),f(old["selected"]),f(old["selected_minus_parent"]),"["+", ".join(f(old[y]) for y in ("paired95lo","paired95hi"))+"]"])
    lines+=table(["面板","来源","全量父模型","入选模型","差","差的95%区间"],rows)
    lines += [f"主要盲检有 {ref['primary']['payload']['parents']} 个安装，{ref['primary_unknown_near_zero_queries']} / {ref['primary_unknown_total_queries']} 个未知项真实变化处于预登记的 0.01 mm 近零范围。总位置与姿态六个输出在盲检两条路线间的最大数值差为 {ref['max_total_difference']:.3g}。",
        "","[完整新盲分层](../pairs/response_study_v2/blind/response_by_condition.csv) · [历史三模型逐项结果](../pairs/historical_e2/blind/历史三模型对照.md)","",
        "## 部署条件对主要收益的影响",""]
    strat=read(s/"model/runs/selected_blind_strata.json")["central"]
    lines+=table(["观测制度 / 条数","负载：父 / 入选（mm）","未知：父 / 入选（mm）"],[[k," / ".join(map(f,(v["parent"][0],v["selected"][0])))," / ".join(map(f,(v["parent"][1],v["selected"][1])))] for k,v in strat.items()])
    lines+=["16 条预算取自 16 个姿态，64 条预算取自 32 个姿态。预算与同姿态换载配对数一起变化，不能把这一列简单解释成支持条数本身的作用。逆解需要有效名义几何、可用柔顺性和负载质量/质心，以及至少四个同姿态跨负载支持组。仅位置或证据不足时，仍可运行原条件模型与学习分配层。",""]
    other=[]
    for kind,src in (("com","payload"),("installation","installation"),("installation","unknown"),("unknown","payload"),("coupled","payload"),("coupled","unknown")):
        z=ref["mechanisms"][kind][src]["mm"];other.append([kind,src,f(z["parent"]),f(z["selected"]),f(z["selected_minus_parent"])])
    lines+=table(["其他盲干预","评价来源","父模型（mm）","入选（mm）","差（mm）"],other)
    lines+=["独立干预仍由同一套 Isaac/PhysX 基础生成设施产生。这里考察新安装、扰动强度和未见组合，尚不能证明对所有模拟机制或真实误差源都成立。","",
        "## 常规工况、姿态和既有实机",""]
    std=read_csv(s/"reports/standard_source_shifts.csv")
    lines+=table(["原测试集","来源","全量父 RMSE","入选 RMSE","相对变化"],[[x["case"],x["source"],f(x["parent"]),f(x["selected"]),f"{float(x['relative_percent']):+.2f}%"] for x in std if x["case"]=="test_balanced" and x["unit"]=="mm"])
    d=ref["mechanisms"]["flex"]
    lines+=table(["盲柔顺干预的姿态响应","父模型（°）","入选（°）"],[[k,f(d[k]["deg"]["parent"]),f(d[k]["deg"]["selected"])] for k in ("installation","joint","payload","unknown")])
    real=read(s/"real_replay/finished.json");r=real["gtpn_and_paper_by_robot"]
    lines+=table(["已有实机，64条支持","三轴宏 MAE（mm）","历史绝对线","同支持GTPN配对门限"],[[name,f(z["candidate_macro_mae_mm"]),"通过" if z["historical_point_pass"] else "未通过","通过" if z["paired_single_ratio_upper95_pass"] else "未通过"] for name,z in r.items()])
    lines+=["![盲柔顺干预和常规绝对分量的配对误差变化](source_tradeoff.png)",""]
    lines+=["已有四台实机没有逐来源真值。这次检验记录了模型对总量及公开补全的保持情况。项目原始计量数据、此前已评分的测试集、全新仿真安装和外部实机分别列示。","",
        "[常规来源全量复核、区间和坐标系](standard_source_shifts.csv) · [四机复验](../real_replay/finished.json)","",
        "## 共同任务与模型消融","",
        f"下表含 {len(reg)} 个登记条目，其中有零变化参照、同一路线的不同训练版本和架构消融。各行在相同的新安装和遮挡条件上评分。总位置覆盖全部条件，总姿态限完整字段条件，使依赖姿态支持的路线可直接对照。两列分量只取主要柔顺干预。",""]
    rows=[]
    for method in reg:
        get=lambda subset,metric:f(point.get((method,subset,metric)))
        rows.append([method,get("all","total.position_mm"),get("profile=full","total.orientation_deg"),get("mechanism=flex","payload.response_mm"),get("mechanism=flex","unknown.response_mm")])
    lines+=table(["登记方法","总位置（mm）","总姿态（°）","负载响应（mm）","未知响应（mm）"],rows)
    lines+=["归因方法只在其原生输出上比较。物理加 GP 的未知项对应模型定义的残差。学习路线中，直接集合模型的未知项虚假响应较小，同一批查询上的负载响应误差较高。用两个端点共同判定可避免低响应预测获得片面优势。两个直接集合版与交叉注意力版各在原训练的 6,024,995 条观测上做两轮全量更新；四项普通再训练控制各使用相同的 4056 个配对训练任务。","",
        "[技术路线与输出能力](comparison_logic.md) · [全量训练核验](../comparison/controls_done.json) · [全部条件得分](../comparison/panels/independent_final/macro.csv) · [配对区间](../comparison/panels/independent_final/paired_model_bootstrap.csv) · [补全](../comparison/panels/independent_final/completion.csv)","",
        "## 外部 KR300","",
        "第三方在同一台 KR300 的两个工作区采集了 6600 条激光测量记录。用公开名义运动学与工具偏置恢复目标 TCP。在相同关节命令上以实测换载差验证总响应。64 条支持记录对应 32 个支持姿态，下表按正式外测协议对姿态组等权，并汇总 5 次固定支持抽样。",""]
    verified=read_csv(ex/"paired_pose_intervals.csv")+read_csv(ex/"paired_GTPN64.csv")
    def extval(n,w,field):
        ref="parent" if n=="candidate" else n
        matches=[v for v in verified if v["workspace"]==str(w) and v["mode"]=="local_known" and v["support"]=="64" and v["reference"]==ref and v["metric"]==field]
        if len(matches)!=1:raise ValueError("Missing matched external reading: "+str((n,w,field,len(matches))))
        return f(matches[0]["candidate_mm" if n=="candidate" else "reference_mm"])
    rows=[]
    for n in ("zero","physical","gp","physical_gp","robust_geometry","set_total_full","set_parts_full","GTPN","parent","candidate"):
        rows.append([n,*[extval(n,w,"group_balanced_XYZ_MAE") for w in (1,2)],*[extval(n,w,"paired_delta_vector_RMSE") for w in (1,2)]])
    lines+=table(["外部方法","工作区1 MAE","工作区2 MAE","4→120 kg 工作区1 RMSE","4→120 kg 工作区2 RMSE"],rows)
    lines+=["位置与响应均以 mm 为单位，二者使用不同统计量。公开数据只直接验证可测的总位置与换载响应。真实姿态与各物理来源没有逐项真值。仅凭这些离线残差也无法推断补偿后重新到位的精度。","",
        "[外部方法、GTPN、质量补全与迁移全表](../external/第三方KR300实测结果.md) · [外部数据 DOI](https://doi.org/10.57745/DWUC0H)","",
        "## 工件","",
        "[可部署权重、代码与输入样例](../models/"+sel["candidate"]+"/使用说明.md) · [权重与对照锁定记录](../selection/locked.json) · [两套独立评分的一致性](../selection/external_unlock.json) · [项目全量复验收据](../selection/replays_complete.json)"]
    report=s/"reports/research_results.md";report.write_text("\n".join(lines)+"\n")
    write(s/"reports/complete.json",dict(candidate=sel["candidate"],weights_sha256=sel["checkpoint_sha256"],report_sha256=digest(report),
        blind_response_sha256=digest(blind/"finished.json"),comparisons_sha256=digest(scores/"summary_receipt.json"),external_sha256=digest(ex/"complete.json"),
        source=str(Path(__file__).relative_to(ROOT)),source_sha256=digest(Path(__file__))))
    print("Combined study report verified and written",report,flush=True)
if __name__=="__main__":main()

