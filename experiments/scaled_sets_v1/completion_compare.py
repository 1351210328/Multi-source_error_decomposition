"""Coverage and physical-unit error of the paired completion predictions on the common panel."""
from pathlib import Path
from collections import defaultdict
import csv,json,time
import numpy as np
from publish import HERE,ROOT,SELECT,STAGES,read

UNITS={'installation_translation_mm':'mm','installation_rotation_wxyz':'deg','joint_offset_deg':'deg',
       'joint_compliance_rad_per_nm':'rad/(N*m)','mass_kg':'kg','com_flange_mm':'mm'}

def aggregate(folder,design):
    totals=defaultdict(lambda:np.zeros(4,dtype=np.float64))
    for sid in design['ids']:
        rows=read(folder/(sid+'.json'))
        for row in rows:
            for key,info in row['metrics']['completion'].items():
                totals[key]+=[info['count'],info['estimated'],info['squared_error_sum'],info['abs_error_sum']]
    result={}
    for k,(count,n,sq,ab) in totals.items():
        result[k]={'unit':UNITS[k],'masked_truth_count':int(count),'completed':int(n),'coverage':float(n/count) if count else None,
                   'rmse_on_completed':float(np.sqrt(sq/n)) if n else None,'mae_on_completed':float(ab/n) if n else None}
    return result

def export(stage,summary):
    design=read(SELECT/'design.json');rows=[];previous={}
    for name in summary['development']:
        if '_set_total_' in name:continue
        root=HERE/'results'/name/'panel' if '_set_parts_' in name else SELECT/'results'/name
        info=aggregate(root,design)
        masks={k:v['masked_truth_count'] for k,v in info.items()}
        if previous and previous!=masks:raise ValueError('Compared methods did not have the same hidden targets')
        previous=masks
        for k,v in info.items():rows.append({'method':name,'field':k,**v})
    out=HERE/'results'/stage
    tmp=out/'completion.csv.partial'
    with tmp.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    tmp.replace(out/'completion.csv')
    lines=['# 统一虚拟开发面板的补全比较','','表内按隐藏参数的真值槽位汇总，旋转四元数计为一个姿态，误差单位为度。每行覆盖率以同类型全部缺失真值为分母，RMSE以实际返回 imputed 的槽位为分母。不同方法可能补全不同的子集，需将覆盖与误差成对解释。直接总误差网络没有补全头。真实开发只评分实测总位置。','','| 方法 | 隐藏字段 | 覆盖率 | 补全子集RMSE | 单位 |','|---|---|---:|---:|---|']
    for r in rows:
        v=r['rmse_on_completed']
        lines.append(f"| {r['method']} | {r['field']} | {r['coverage']:.1%} | "+(f'{v:.5g}' if v is not None else '—')+f" | {r['unit']} |")
    tmp=out/'completion.md.partial';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(out/'completion.md')

if __name__=='__main__':
    done=set();prior={}
    while len(done)<len(STAGES):
        for st in STAGES:
            path=HERE/'results'/st/'development.json'
            if path.is_file() and st not in done:
                summary=read(path);names=tuple(summary['development'])
                if prior.get(st)!=names:
                    export(st,summary);prior[st]=names;print(st,names,flush=True)
                if len(names)==4:done.add(st)
        if len(done)<len(STAGES):time.sleep(30)

