"""Score every record of the six external installations using the sealed public forward."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from evidence import H,R,guard,load,plans,receipts,sha,stamp,write

sys.path.insert(0,str(R))
from training.bridge import BUDGETS,episode,make_scene,stable,subsets
from training.model import load_model,predict

SOURCE=['安装平移','等效关节零偏','负载响应','未知误差场']
TOL=0.158004

def one(spec,net):
    sid=spec['scene_id']
    src=H/'generated'
    with np.load(src/'arrays'/(sid+'.npz'),allow_pickle=False) as z:
        arr={k:z[k] for k in z.files}
    scene=make_scene(arr,load(src/'scenes'/(sid+'.json')),load(src/'models'/(spec['model']+'.json')))
    N=len(scene['pose'])
    if len(np.unique(scene['pose']))!=200:raise ValueError('Unique commanded poses')
    result=[]
    for b in BUDGETS:
        hits=np.zeros((4,3),np.int64);sse=np.zeros((4,2));tot=np.zeros((2,2));geo=np.zeros(2);visited=np.zeros(N,np.uint8)
        worst=0.;fold_details=[]
        for i,(s,q) in enumerate(subsets(scene,b,stable(sid,'evaluation'))):
            if len(s)!=b or set(scene['pose'][s])&set(scene['pose'][q]) or set(s)&set(q):raise ValueError('Support/query pose leak')
            fold_details.append({'support':len(s),'unique_support_poses':len(np.unique(scene['pose'][s])),'queries':len(q),
                'support_record_ids_sha256':hashlib.sha256(np.asarray(s,dtype='<i8').tobytes()).hexdigest(),'query_record_ids_sha256':hashlib.sha256(np.asarray(q,dtype='<i8').tobytes()).hexdigest()})
            public,true=episode(scene,s,q,'position_only',seed=stable(sid,'evalmask'))
            base=predict(net,public,refine=False)
            out=predict(net,public,refine=True)
            if not torch.equal(base['total'],out['total']):raise RuntimeError('Source refinement changed frozen total')
            v=out['parts'].detach().cpu().double().numpy();p=out['total'].detach().cpu().double().numpy();y=true.detach().cpu().double().numpy()
            err=v-y;closure=np.max(np.abs(v.sum(1)-p));worst=max(worst,float(closure))
            if not np.isfinite(err).all() or closure>1e-7:raise ValueError('External closure or finite-value check')
            hits+=(abs(err[:,:,:3])<=TOL).sum(0)
            sse+=(err.reshape(-1,4,2,3)**2).sum((0,3))
            for j,reference in enumerate((y.sum(1),scene['observation'][q])):
                tot[j]+=((p-reference).reshape(-1,2,3)**2).sum((0,2))
                angles=(Rotation.from_rotvec(p[:,3:],degrees=True)*Rotation.from_rotvec(reference[:,3:],degrees=True).inv()).magnitude()*180/np.pi
                geo[j]+=np.sum(angles**2)
            np.add.at(visited,q,1)
        if not np.all(visited==1):raise RuntimeError('Every observation must be queried once per budget')
        result.append({'scene_id':sid,'support_records':b,'queries':N,'axis_hits':hits.tolist(),'part_squared_vector_error':sse.tolist(),
            'total_squared_vector_error':tot.tolist(),'attitude_squared_geodesic_deg':geo.tolist(),'max_closure':worst,'folds':fold_details})
    return result

def summarize(rows):
    n=sum(r['queries'] for r in rows);h=np.sum([r['axis_hits'] for r in rows],0);sse=np.sum([r['part_squared_vector_error'] for r in rows],0)
    totals=np.sum([r['total_squared_vector_error'] for r in rows],0);geo=np.sum([r['attitude_squared_geodesic_deg'] for r in rows],0)
    macro=np.mean([np.sum(r['axis_hits'],axis=1)/(3*r['queries']) for r in rows],0)
    return dict(queries=n,trials=12*n,hits=h.sum().item(),pooled_hit_fraction=float(h.sum()/(12*n)),source_hit_fraction=(h.sum(1)/(3*n)).tolist(),
        axis_hit_fraction=(h/n).tolist(),equal_install_source_hit_fraction=macro.tolist(),equal_install_pooled_hit_fraction=float(macro.mean()),
        source_position_rms_mm=np.sqrt(sse[:,0]/n).tolist(),source_orientation_rms_deg=np.sqrt(sse[:,1]/n).tolist(),
        conditional_total_rms=np.sqrt(totals[0]/n).tolist(),observed_total_rms=np.sqrt(totals[1]/n).tolist(),
        conditional_attitude_geodesic_rms_deg=float(np.sqrt(geo[0]/n)),observed_attitude_geodesic_rms_deg=float(np.sqrt(geo[1]/n)),
        max_closure=max(r['max_closure'] for r in rows))

def main():
    path=guard();n=receipts();torch.set_num_threads(1)
    net=load_model(path).eval();rows=[]
    with torch.inference_mode():
        for spec in plans():
            rows.extend(one(spec,net))
    sums={str(b):summarize([r for r in rows if r['support_records']==b]) for b in BUDGETS}
    assert all(v['queries']==n for v in sums.values())
    report=dict(checkpoint_sha256=sha(path),unique_query_rows=n,installations=6,models=1,profile='position_only',tolerance_mm=TOL,
        per_budget=sums,all_budgets=summarize(rows),by_install=[dict(scene_id=r['scene_id'],support_budget=r['support_records'],**summarize([r])) for r in rows],
        raw_cells=rows,items=SOURCE,source_target='observed deterministic error sources and conditional mean of unknown field')
    write(H/'scores.json',report)
    lines=['## 历史 43 款之外的 FANUC M-800/60-20B','',
      f'正式主训练和主测试结束后，在独立预登记的 6 个安装中生成 {n:,} 条记录。六档支持数量均使用相同的冻结权重。模型接收标称六轴和末端位姿，支持集另含实测位置。按各安装分组，所有记录在每档中恰作一次查询。',
      '','| 支持记录 | 安装平移命中 | 等效关节零偏命中 | 负载命中 | 未知场命中 | 四项总体 | 总位置 RMS，mm | 总姿态 RMS，° |','|---:|---:|---:|---:|---:|---:|---:|---:|']
    for b,v in sums.items():
        values=' | '.join(f'{x:.1%}' for x in v['source_hit_fraction'])
        lines.append(f"| {b} | {values} | {v['pooled_hit_fraction']:.1%} | {v['observed_total_rms'][0]:.4f} | {v['observed_total_rms'][1]:.4f} |")
    lines+=['','命中对应单个世界坐标轴的来源残差绝对值不超过 0.158004 mm。总位置与姿态以仿真观测为参照，分别计算三维残差向量模长的 RMS 和旋转向量差的 RMS。条件均值对照、姿态测地角、逐安装结果及六个安装的等权汇总见 scores.json。该测试覆盖一个商品型号，使用与主数据一致的合成误差规律；工程误差强度取 M-710iC/50 的预设值。','']
    (H/'RESULTS.md').write_text('\n'.join(lines))
    stamp('passed',{'checkpoint_sha256':sha(path),'actual_installations':6,'unique_queries':n,'summary':report['all_budgets'],'per_budget':sums})
    print('Completed external locked inference',n,flush=True)
if __name__=='__main__':main()
