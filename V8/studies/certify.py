"""Independent reconciliation of frozen scores against generation receipts and exact per-axis non-regression."""
from pathlib import Path
from collections import Counter
import csv,json
import numpy as np
from .conditions import V,read,sha,panel,masks,KINDS
from .score import SOURCES,AXES,dump,model_manifest
from V8.training.bridge import BUDGETS
H=V/'studies'
def audit(name,rows):
    root=V/name;design=read(root/'SCORE_DESIGN.json');lock=read(root/'SCORING_LOCK.json');doc=read(root/'COMPLETE.json')
    assert lock['model']==model_manifest() and doc['signature']==sha(root/'SCORING_LOCK.json') and lock['spec']==sha(root/'SCORE_DESIGN.json')
    for f,s in {**design['files'],**{str((root/f).relative_to(V)):s for f,s in doc['output_hashes'].items()}}.items():assert sha(V/f)==s
    specs=panel(name);assert design['scene_ids']==[r['scene_id'] for r in specs]
    if name=='external_m800':
        native=read(root/'qualification/PASSED.json')
        assert native['native_dof_names']==['J1','J2','J3','J4','J5','J6'] and native['positive_masses'] and native['native_cooked_shapes']==7 and native['all_link_kinematics_poses']>=24
        for file,value in native['asset_layer_sha256'].items():assert sha(Path(file))==value
    src=V/'generation' if name=='studies' else root/'generated';roles=Counter();total=Counter()
    logs={c['scene']:c['cell_sha'] for c in doc['manifest']};rr={c['scene']:c['receipt'] for c in doc['inputs']};obs={};flags=Counter()
    for r in specs:
        sid=r['scene_id'];m=r['model'];rp=src/'receipts'/f'{sid}.json';rc=read(rp);assert sha(rp)==rr[sid] and rc['model']==m and rc['frame']=='world'
        for f,s in rc['sha256'].items():assert sha(src/f)==s
        cfg=read(src/'scenes'/f'{sid}.json')
        assert cfg['nominal_base_position_scene_mm']==[0,0,0] and cfg['nominal_base_quaternion_wxyz']==[1,0,0,0]
        assert 'merged into joint_offset_deg[0]' in cfg['installation_transform_rule'] and len(cfg['joint_offset_deg'])==6
        assert 'installation_rotation_wxyz' not in cfg and 'installation_rotvec_deg' not in cfg
        file=root/'cells'/f'{sid}.npz';assert sha(file)==logs[sid];roles[(r['role'],m)]+=1
        with np.load(file,allow_pickle=False) as z:
            n=z['n'];delta=z['fold_source_moment_delta'];bad=(delta[...,0]<0)|(delta[...,1]>0)|(delta[...,2]>0)
            assert int(n[0,0,0])==rc['rows'] and np.array_equal(n,z['foldn'].sum(-1)) and np.all(n==rc['rows'])
            assert z['maxclosure'].max()<1e-8 and np.isfinite(delta).all()
            for key,arr in (('absolute_sum',z['source']),('total_sum',z['total'])):assert np.isfinite(arr).all()
            assert not np.any(delta[...,:3,:,:]) and not np.any(delta[...,3:,:])
            for bi,ip,iv,fold,j,a in np.argwhere(bad):
                dif=delta[bi,ip,iv,fold,j,a];rows.writerow([name,r['role'],m,sid,int(BUDGETS[bi]),masks(name)[ip],KINDS[name][iv],int(fold),SOURCES[j],AXES[a],*dif.tolist()])
            x=z['source'][:,:,:,1]-z['source'][:,:,:,0]
            # Each model's fold statistics were added separately, so exact change zeros are
            # checked per fold above. A sum of floating-fold differences can differ at roundoff.
            agg=delta.sum(3);assert np.allclose(x,agg,rtol=1e-10,atol=2e-6)
            for iv,key in enumerate(KINDS[name]):
                flags[(key,'bad')]+=int(bad[:,:,iv].sum());flags[(key,'ineq')]+=int(np.count_nonzero(delta[:,:,iv]));flags[(key,'folds')]+=int(z['foldn'][:,:,iv].size)
                flags[(key,'query')]+=int(n[:,:,iv].sum());flags[(key,'changed')]+=int(z['foldchanged'][:,:,iv].sum());flags[(key,'eligible_gate')]+=int(z['foldgate'][:,:,iv].sum())
            total['rows']+=rc['rows'];total['query']+=int(n.sum());total['regressed']+=int(bad.sum());total['source_axes']+=int(bad.size)
    assert total['query']==doc['query_exposures'] and total['rows']==doc['unique_observations']
    return dict(sites=len(specs),models=len({m for role,m in roles}),raw=dict(total),conditions={k:{f:v for (x,f),v in flags.items() if x==k} for k in KINDS[name]},report=sha(root/'COMPLETE.json'),data_cert=(sha(root/'DATA_VERIFIED.json') if name!='studies' else sha(V/'generation/plan.jsonl')))
def main():
    fp=H/'source_regressions.csv';temp=fp.with_suffix('.tmp');final={}
    with temp.open('w',newline='') as w:
        wr=csv.writer(w);wr.writerow(('panel','role','model','scene','support_budget','mask','variant','fold','source','axis','candidate_minus_baseline_hits','candidate_minus_baseline_abs_sum','candidate_minus_baseline_squared_sum'))
        for name in KINDS:final[name]=audit(name,wr)
    temp.replace(fp);cluster=read(H/'CLUSTER_INTERVALS.json');assert cluster['input_sha']==sha(H/'COMPLETE.json')
    cert=dict(checkpoint=read(H/'SCORING_LOCK.json')['model']['weights'],panels=final,strict_gate='Fail any source/axis/fold/condition if hits decrease or either actual error sum increases; zero tolerance; counts retained per fail. Known-source and all angle outputs checked directly at inference.',failed_cells_file_sha256=sha(fp),cluster_sha256=sha(H/'CLUSTER_INTERVALS.json'),method_sha=sha(Path(__file__)))
    dump(H/'INDEPENDENT_AUDIT.json',cert)
    out=['# V8 冻结模型专项审计','','物理仿真和训练权重均来自当轮 V8。参考主干与完整候选使用同一 checkpoint。位置评估容差固定为 ±0.158004 mm，姿态容差为 ±0.003593876849°。两折按不同指令姿态组成支持和查询，同一姿态的不同负载、重复到达行随同划分。','', '| 面板 | 型号数 | 安装数 | 独立行数 | 查询暴露次数 | 出现下降的分量单轴条件数 |','|---|---:|---:|---:|---:|---:|']
    for k,a in final.items():
        out.append(f"| {k} | {a['models']} | {a['sites']} | {a['raw']['rows']:,} | {a['raw']['query']:,} | {a['raw']['regressed']:,} |")
    out+=['','下表在同一安装、同一折、同一支持数、同一可用字段和同一误差来源/坐标轴下检查三件事：候选命中数是否减少、绝对误差和是否增加、平方误差和是否增加。任一项下降即计入。','','| 局部挑战工况 | 查询次数 | 实际改变查询数 | 下降的来源/轴条件数 |','|---|---:|---:|---:|']
    for k,d in final['challenges']['conditions'].items():
        out.append(f"| {k} | {d['query']:,} | {d['changed']:,} | {d['bad']:,} |")
    out+=['','world 表示对世界坐标记录加入固定尺度/剪切和轻微非线性扰动。link 表示用一个内部联接点的微小转角产生参考位置偏差。cmd 仅改变指令位置，common 同时改变指令与观测。off0–off3 依次将安装平移、关节偏置、负载柔顺响应、未知场关闭。','', '六个完全留出的商品型号和 37 个出现过的型号分别在原误差场与替换的谱函数误差场下评估；M800 另进行了商品资产资格校验。型号/安装分层自举的配对差和干预响应区间见 CLUSTER_INTERVALS.json。每个受影响来源和坐标轴的查询条件见 source_regressions.csv；三个目录的 RESULTS.md、axis_accuracy.csv、total_accuracy.csv 和 source_response.csv 给出绝对指标。']
    (H/'SUPPLEMENTAL_AUDIT.md').write_text('\n'.join(out)+'\n');print(json.dumps(final,indent=2))
if __name__=='__main__':main()

