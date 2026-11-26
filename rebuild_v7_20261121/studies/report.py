"""Tabulate paired responses and the crossed geometry/field comparison without fitting parameters."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
H=Path(__file__).resolve().parent
PROFILE=('position_only','scene_hidden','mixed','full')
BUDGET=(8,16,32,64,128,256)
SRC=('安装平移','等效关节零偏','负载响应','未知误差场')
def read(p):return json.loads(p.read_bytes())
def dump_csv(name,rows):
    with (H/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    design=read(H/'panel_design.json');docs=[]
    for sid in design['scene_ids']:
        with np.load(H/'cells'/(sid+'.npz'),allow_pickle=False) as z:
            docs.append({k:z[k] for k in z.files})
    models=np.array([str(q['model']) for q in docs]);roles=np.array([str(q['role']) for q in docs])
    arrays={k:np.stack([d[k] for d in docs]) for k in ('n','hits','sse','total_sse','effect')}
    assert len(docs)==86 and np.all(arrays['n']>0)
    effects=[];factors=[];pers=[]
    for role in ('test','heldout_model'):
        select=np.where(roles==role)[0];types=np.unique(models[select])
        for pi,p in enumerate(PROFILE):
            for b in ('pooled',*BUDGET):
                bi=np.arange(len(BUDGET)) if b=='pooled' else [BUDGET.index(b)]
                def get(k):return np.take(arrays[k][select,:],bi,axis=1)[:,:,pi].sum(1)
                n=get('n');N=int(n.sum());eff=get('effect').sum(0);hits=get('hits');ss=get('sse');tt=get('total_sse')
                for i in range(4):
                    for k in range(4):
                        for domain,unit in enumerate(('mm','degree')):
                            pre,truth,diff,dot=eff[i,k,domain]
                            threshold=1e-16*N
                            effects.append(dict(arm_split=role,profile=p,budget=b,switched=SRC[i],output=SRC[k],unit=unit,query_budget_pairs=N,predicted_response_rms=float(np.sqrt(pre/N)),true_response_rms=float(np.sqrt(truth/N)),paired_error_rms=float(np.sqrt(diff/N)),relative_error_vs_zero=float(np.sqrt(diff/truth)) if truth>threshold else None,projected_gain=float(dot/truth) if truth>threshold else None))
                for law,name in enumerate(('native_smooth','alternative_spectral')):
                    by=hits[:,law].sum((1,2));p_model=[]
                    for model in types:
                        ix=models[select]==model
                        frac=float(by[ix].sum()/(12*n[ix].sum()))
                        p_model.append(frac)
                        pers.append(dict(split=role,model=model,profile=p,budget=b,field=name,hits=int(by[ix].sum()),trials=int(12*n[ix].sum()),fraction=frac,position_total_rms_mm=float(np.sqrt(tt[ix,law,0].sum()/n[ix].sum()))))
                    factors.append(dict(split=role,models=len(types),installs=len(select),profile=p,budget=b,field=name,hits=int(by.sum()),trials=12*N,pooled_hit=float(by.sum()/(12*N)),equal_model_hit=float(np.mean(p_model)),total_position_rms_mm=float(np.sqrt(tt[:,law,0].sum()/N)),total_rotation_rms_deg=float(np.sqrt(tt[:,law,1].sum()/N)),**{'source_'+str(i)+'_rms_mm':float(np.sqrt(ss[:,law,i,0].sum()/N)) for i in range(4)}))
    dump_csv('source_response.csv',effects);dump_csv('factorial.csv',factors);dump_csv('models.csv',pers)
    text=['# 配对来源变化与整型号留出测试','','此报告使用完整生成、训练、开发校验后冻结的重构检查点。两个几何组各取每款型号的两个测试安装；每次以本工作区的支持测量预测同一工作区的其他姿态。位置固定容差 0.158004 mm。','',
    '## 当单独关闭一个来源时，其响应被分给了谁','',
    '下表为训练中出现过的型号在新安装上的结果，支持仅含实测位置、理论关节角和理论位姿，六个支持数量档位合并。每格按“预测响应 / 真实响应 / 响应残差”给出三维向量 RMS，单位 mm。行表示对同一批安装关闭的来源，列表示模型输出的来源。所有单元均对比原生反事实标签，包含实际存在的机械交互。','',
    '| 关闭的来源 | '+' | '.join(SRC)+' |','|---|'+'---:|'*4]
    for i in SRC:
        row=[f"{j['predicted_response_rms']:.4f} / {j['true_response_rms']:.4f} / {j['paired_error_rms']:.4f}" for j in effects if (j['arm_split'],j['profile'],j['budget'],j['switched'],j['unit'])==('test','position_only','pooled',i,'mm')]
        text.append('| '+i+' | '+' | '.join(row)+' |')
    text+=['','## 型号和误差函数分别改变','', '同一安装上的两种函数复用关节指令、质量、支持、掩码及重复噪声；对生成的替代函数按轴匹配原场 RMS。此处仍为仅有支持实测位置的条件。','',
    '| 型号组 | 未知场 | 型号数 | 安装数 | 四来源合并单轴命中率 | 型号等权命中率 | 总位置 RMS（mm） |',
    '|---|---|---:|---:|---:|---:|---:|']
    for r in factors:
        if r['budget']=='pooled' and r['profile']=='position_only':
            text.append(f"| {r['split']} | {r['field']} | {r['models']} | {r['installs']} | {100*r['pooled_hit']:.2f}% | {100*r['equal_model_hit']:.2f}% | {r['total_position_rms_mm']:.4f} |")
    text+=['','另见 source_response.csv 的两组型号、所有支持规模和可见性下的分量响应矩阵与主方向增益；factorial.csv 给出两种未知场的配对评价；models.csv 提供每款机器人独立结果。整型号留出的600个安装全量结果以训练发布目录中的正式测试表为准。']
    (H/'RESULTS.md').write_text('\n'.join(text)+'\n')
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    allfiles=[H/f for f in ('panel_design.json','variants.py','run_panel.py','report.py','RESULTS.md','source_response.csv','factorial.csv','models.csv')]
    out={'model_release':sha(H.parent/'training/release.json'),'files':{p.name:sha(p) for p in allfiles},'per_installation':{sid:sha(H/'cells'/(sid+'.npz')) for sid in design['scene_ids']}}
    (H/'receipt.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()

