"""Current deployment code replay against frozen group-disjoint real measurements, local datum convention."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,hashlib,os
import numpy as np
import torch
H=Path(__file__).resolve().parent
R=next(p for p in H.parents if (p/'scripts/network_python').is_file())
F=R/'experiments/full_coverage_v2/evaluation'
sys.path[:0]=[str(F),str(R)]
import evaluate as old
from experiments.marginal_hits_v7 import predict_world as v7
from inference.predict import FrozenScenePredictor
V6=R/'experiments/source_identification_v6/mechanics/load_gate'
HIST=R/'experiments/source_refinement_v3/real_replay'
SRC=('installation','joint','payload','unknown')
def init():
    global model,parent,manifest,records,hist
    torch.set_num_threads(1)
    model=v7.load_predictor();parent=FrozenScenePredictor(V6/'best.pt')
    manifest=old.frozen_manifest();records=old.projected_records(manifest,'test')
    hist=old.read(HIST/'finished.json')
def ordered(a):
    rows=a['query']
    if a['output_frame']!='world' or [r['query_index'] for r in rows]!=list(range(len(rows))):raise ValueError('Bad output metadata')
    return np.array([z['total']['position_mean_mm']+z['total']['orientation_rotvec_deg'] for z in rows])
def run(cell):
    code,n,seed=cell;meta=manifest[code];sp=meta['support_order'][str(seed)][:n];q=meta['partitions']['test']
    if len(set(sp))!=n or {meta['group_id'][i] for i in sp}&{meta['group_id'][i] for i in q}:raise ValueError('Pose leakage')
    pub=old.task_input(code,sp,q,records[code]);cs=pub['scene']['coordinate_system']
    cs['output_frame']='world'
    cs['scene_frame']={'datum':'fixed dataset-local reference; physical base registration unverified'}
    for row in pub['support']+pub['query']:
        if not row['target_pose'].get('orientation_available') or len(row['command_joint_deg'])!=6:raise ValueError('Incomplete mandatory command')
        if len(row['target_pose']['position_mm'])!=3:raise ValueError('Missing target position')
    if any('total_position_error_mm' in row or 'actual_orientation_wxyz' in row or 'measured_position_mm' in row for row in pub['query']):raise ValueError('Query leakage')
    input_sha=hashlib.sha256(json.dumps(pub,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    y=np.stack([records[code][i]['y'] for i in q]);target=np.stack([records[code][i]['p'] for i in q]);groups=np.array([meta['group_id'][i] for i in q]);key=f'{code}_n{n}_s{seed}'
    ref=HIST/'cells'/key;old.verify_cell(ref)
    if old.digest(ref/'commit.json')!=hist['cell_commits'][key]:raise ValueError('Historical cell changed')
    with np.load(ref/'predictions.npz',allow_pickle=False) as a:
        if list(a['support'])!=sp or list(a['query'])!=q or not np.array_equal(y,a['truth']):raise ValueError('Historical identities/truth differ')
        baseline=a['gtpn_single'].copy();historic=a['total'][:,:3].copy()
    v=v7.predict(model,pub);v6=v7.predict(parent,pub)
    z=ordered(v);zt=ordered(v6)
    if not np.array_equal(z,zt):raise ValueError('V7-vs-V6 six-dimensional total changed')
    source=np.array([[item['contributions'][p]['position_mean_mm']+item['contributions'][p]['orientation_rotvec_deg'] for p in SRC] for item in v['query']])
    closure=float(abs(source.sum(1)-z).max())
    if not np.isfinite(source).all() or not np.isfinite(z).all() or closure>5e-5:raise ArithmeticError('Invalid published outputs')
    dst=H/'cells'/(key+'.npz')
    np.savez_compressed(dst,query=q,support=sp,group=groups,target=target,truth=y,total=z,total_v6=zt,parts=source,historical_total_position=historic,gtpn=baseline)
    return {'code':code,'n':n,'seed':seed,'file':dst.name,'nq':len(q),'ng':len(set(groups)),'closure':closure,'exact_v6_total':True,'input_sha256':input_sha,'predictions_sha256':old.digest(dst),'historical_commit_sha256':old.digest(ref/'commit.json'),'support_groups':len(set(meta['group_id'][i] for i in sp)), 'v7':old.metrics(y,z[:,:3]),'gtpn':old.metrics(y,baseline),'v3':old.metrics(y,historic),'history_dmax':float(np.max(np.abs(z[:,:3]-historic)))}
def mean(cells,model):
    return {k:np.mean([c[model][k] for c in cells],axis=0).tolist() for k in cells[0][model]}
def main():
    if Path(sys.executable).parent.parent.name!='genshin':raise RuntimeError('genshin interpreter required')
    vlock=H.parents[2]/'bounded_field/release/lock.json'
    pro={'project_model':'v7 bounded field release','role':'physical real data, reuse historical locked test queries','v7_checkpoint':old.digest(vlock.parent/'best.pt'),'lock':old.digest(vlock),'v6_checkpoint':old.digest(V6/'best.pt'),'evaluating_code':old.digest(H/'run.py'),'project_adapter':old.digest(R/'evaluation/v003/real_data.py'),'reader':old.digest(F/'common.py'),'records_manifest':old.digest(R/'evaluation/v001/manifest.json'),'historical':old.digest(HIST/'finished.json'),'score':'per-support draw, same held-out rows; arithmetic mean of five draw-level metrics','budget':list(old.BUDGETS),'seeds':list(old.SEEDS),'datum':'Per dataset assume nominal commanded TCP and observed TCP already use a common fixed local reference; nominal origin and orientation set to identity by convention. Physical base/world registration is unknown. Model default gravity [0,0,-9.81] m/s2 is unmeasured. No measurement-based registration.','command_orientation':{'UR5':'CSV commanded TPC_Rx/Ry/Rz rotation vector in radians','R2700':'FK of frozen KUKA nominal xacro, TCP axes defined parallel to flange','R3100':'FK of frozen KUKA nominal xacro, TCP axes defined parallel to flange','R3330':'FK of frozen KUKA nominal xacro, TCP axes parallel to flange. Tool offset from support commanded q/XYZ only.'},'missing':'support observed pose angle, joint feedback, installation, joint parameters, load masses and COM absent; no four-source truth. Each row gets its archived anonymous load token.'}
    out=H/'protocol.json'
    if out.exists() and old.read(out)!=pro:raise RuntimeError('Locked protocol differs')
    old.atomic(out,pro);(H/'cells').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=12,initializer=init) as ex:cs=list(ex.map(run,old.CASES))
    comp={};summary={};old_results=old.read(HIST/'finished.json')
    for code in old.ROBOTS:
        summary[code]={}
        for n in old.BUDGETS:
            ls=[c for c in cs if c['code']==code and c['n']==n]
            if len(ls)!=5:raise ValueError('Wrong draw count')
            summary[code][str(n)]={'v7':mean(ls,'v7'),'v3':mean(ls,'v3'),'gtpn':mean(ls,'gtpn'),'nq':ls[0]['nq'],'ng':ls[0]['ng']}
            if abs(old_results['mean_metrics'][code][str(n)]['candidate']['macro_mae']-mean(ls,'v3')['macro_mae'])>1e-10:raise ValueError('Old metric replay failed')
            if n==64:
                va=[];gr=[];gg=None
                for c in ls:
                    with np.load(H/'cells'/c['file']) as a:
                        va.append(a['total'][:,:3]-a['truth']);gr.append(a['gtpn']-a['truth']);gg=a['group']
                b=old.paired_bootstrap(va,gr,gg);mp=old_results['gtpn_and_paper_by_robot'][code]['historical_110pct_marker_mm']
                comp[code]={'paired':b,'gtpn_pass':b['ratio_upper95']<=1.10,'historical_marker':mp,'marker_pass':mean(ls,'v7')['macro_mae']<=mp}
    old.atomic(H/'results.json',{'models':summary,'comparisons64':comp,'cells':cs,'total_cells':len(cs),'unique_records':sum(summary[r]['64']['nq'] for r in old.ROBOTS),'query_draw_evaluations':sum(c['nq'] for c in cs),'all_v6_exact':all(c['exact_v6_total'] for c in cs),'max_closure':max(c['closure'] for c in cs),'protocol_sha256':old.digest(out)})
    print('COMPLETE',len(cs),[(r,summary[r]['64']['v7']['macro_mae']) for r in old.ROBOTS],flush=True)
if __name__=='__main__':main()

