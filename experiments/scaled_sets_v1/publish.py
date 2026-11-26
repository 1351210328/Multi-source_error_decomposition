"""Verify exact support/query row identity against matched mechanistic candidates at each scale."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
from collections import defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SELECT=ROOT/'experiments/audited_selection_v1'
STAGES=('strict_growth_1200','strict_growth_2500','strict_standard')
def read(p):return json.loads(p.read_bytes())
def md(x):return '—' if x is None else f'{x:.4f}'
def collect(folder,design,cohort):
    mapping={};summary=defaultdict(list)
    for sid in design['ids']:
        rows=read(folder/(sid+'.json'))
        points=[]
        for r in rows:
            key=sid,r['frame'],r['profile'],r['records'],r['poses'],r['seed']
            if key in mapping:raise ValueError('Repeated task')
            mapping[key]=r['indices_sha256']
            m=r['metrics'];values={'total_pos':m['position_vector_rmse_mm'],'total_angle':m['orientation_geodesic_rmse_deg']}
            if 'sources' in m:
                for s,v in m['sources'].items():
                    values[s]=v['error_position_rmse_mm'];values[s+'_angle']=v['error_rotvec_rmse_deg']
                values['cancellation']=m['cancelling_position_error_mm'];values['joint_objective']=r['joint_objective']
            points.append(values)
        means={k:float(np.mean([r[k] for r in points])) for k in points[0]}
        summary[cohort['entries'][sid]['model']].append(means)
    return mapping,{k:float(np.mean([np.mean([r[k] for r in per_model]) for per_model in summary.values()])) for k in next(iter(summary.values()))[0]}

def real(n):
    model_dir=ROOT/'runs'/n
    own=HERE/'results'/n/'real'
    if (own/'summary.json').exists():return read(own/'summary.json')
    dest=HERE/'results'/('candidate_'+n)
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/'real/summary.json').exists():
        with (dest/'real.log').open('a') as stream:
            subprocess.run([sys.executable,'-B',str(ROOT/'evaluation/v003/score_frozen.py'),'--model-dir',str(model_dir/'code'),
                 '--checkpoint',str(model_dir/'best.pt'),'--split','development','--budgets','64','--output',str(dest/'real')],cwd=ROOT,
                 stdout=stream,stderr=subprocess.STDOUT,check=True)
    return read(dest/'real/summary.json')

def publish(stage,candidates):
    names=[stage+'_set_total_s17',stage+'_set_parts_s17',*[stage+'_'+c+'_s17' for c in candidates]]
    design=read(SELECT/'design.json');cohort=read(Path(design['cohort']))
    reference={};infos={}
    for n in names:
        baseline='_set_' in n
        folder=(HERE/'results'/n/'panel') if baseline else (SELECT/'results'/n)
        identities,scores=collect(folder,design,cohort)
        if reference and identities!=reference:raise ValueError(f'Unmatched public support/query identities for {n}')
        reference=identities
        development=real(n)
        infos[n]={'virtual':scores,'real64':{k:development[k]['64']['macro_mae'] for k in ('UR5','R2700','R3100','R3330')},
                  'selected_step':read(ROOT/'runs'/n/'selected.json')['step']}
    cfg=read(ROOT/'runs'/names[0]/'config.json')['arguments']
    rows=['# 同尺度集合基线开发比较','',f'规模 {stage}，训练初始化种子17，共{cfg["steps"]}步，每步查询{cfg["queries"]}条；数据清单、各步支持与遮挡任务及选模预算匹配。虚拟面板{len(reference)}个条件，按同一安装内平均、再按机型宏平均。每个真实设备使用64条支持记录，报告5个支持抽样种子的三轴平均绝对误差。','',
       '| 运行 | 虚拟总位置mm | 虚拟总姿态° | 安装mm | 关节mm | 负载mm | 未知mm | UR5 | R2700 | R3100 | R3330 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n,rec in infos.items():
        v=rec['virtual'];rows.append('| '+n+' | '+' | '.join([md(v.get(k)) for k in ('total_pos','total_angle','installation','joint','payload','unknown')]+[md(x) for x in rec['real64'].values()])+' |')
    rows+=['','虚拟位置为三维向量RMSE，虚拟姿态总量使用SO(3)测地RMSE。直接总量集合网络的分量栏目留空。四分量及补全集合基线具有逐项标签、指定字段补全监督和按四项求和的总量。真实数据具备总位置标签。相同训练预算在模型参数数目、实际训练时间和推断计算量上未作等同假设。']
    p=HERE/'results'/stage;p.mkdir(exist_ok=True)
    for filename,s in [('development.md','\n'.join(rows)+'\n'),('development.json',json.dumps({'design_sha256':hashlib.sha256((SELECT/'design.json').read_bytes()).hexdigest(),
            'case_count':len(reference),'all_support_query_row_hashes_equal':True,'development':infos},indent=2)+'\n')]:
        tmp=p/(filename+'.partial');tmp.write_text(s);tmp.replace(p/filename)
    return infos

def main():
    todo=set(STAGES);previous={}
    while todo:
        for stage in list(todo):
            if not all((HERE/'results'/f'{stage}_set_{arm}_s17'/'matched_training.json').exists() for arm in ('parts','total')):continue
            c=[v for v in ('v009','v012') if (SELECT/'results'/f'{stage}_{v}_s17'/'finished.json').exists()]
            if c and previous.get(stage)!=c:
                publish(stage,c);previous[stage]=c
                print('published',stage,c,flush=True)
                if len(c)==2:todo.remove(stage)
        if todo:time.sleep(30)
if __name__=='__main__':main()

