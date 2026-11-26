"""Deterministic grouping and task projection for real metrology."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import csv
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
SOURCES = BASE.parents[1] / "sources"
RAW = next(SOURCES.glob("03*/数据集"))
SEEDS = (17, 29, 41, 53, 67)
BUDGETS = (8, 16, 32, 64)
ROBOTS = ("UR5", "R2700", "R3100", "R3330")

def parse_file(path):
    for enc in ("utf-8-sig", "gb18030"):
        try:
            with path.open(encoding=enc, newline="") as stream:
                return list(csv.DictReader(stream))
        except UnicodeDecodeError:
            pass
    raise ValueError(str(path))

def robot_name(path):
    for needle, code in (("UR5", "UR5"), ("R2700", "R2700"), ("3100", "R3100"), ("3330", "R3330")):
        if needle.lower() in path.as_posix().lower():
            return code
    raise ValueError(path)

def read_records():
    out = defaultdict(dict)
    for path in sorted(RAW.rglob("*.csv")):
        code = robot_name(path)
        if "x1x2x3" in path.name:
            continue
        for rownum, row in enumerate(parse_file(path), 2):
            angle_keys = list("123456") if "1" in row else [f"a{i}" for i in range(1, 7)]
            q, p, obs = [np.array([float(row[k]) for k in cols]) for cols in (angle_keys, list("xyz"), [k+"-real" for k in "xyz"])]
            ref = path.relative_to(RAW).as_posix() + f"#{rownum}"
            ori = np.array([float(row["TPC_R"+k]) for k in "xyz"]) if code=="UR5" else None
            out[code][ref] = dict(q=q, p=p, y=obs-p, rotvec=ori)
    return dict(out)

def components(records):
    keys = sorted(records)
    q = np.vstack([records[k]['q'] for k in keys]) % 360
    tree = cKDTree(q, boxsize=360.)
    parent = list(range(len(keys)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i,j in sorted(tree.query_pairs(0.5, p=np.inf)):
        a,b=find(i),find(j)
        parent[max(a,b)]=min(a,b)
    groups=defaultdict(list)
    for i,k in enumerate(keys):
        groups[find(i)].append(k)
    return list(groups.values())

def fixed_rule(code, k):
    file=k.split("#")[0]
    if code=="R3100":
        if "潘" in file: return "extra"
        for i, name in ((1,'pool'),(2,'pool'),(3,'development'),(4,'test')):
            if f'{i}.csv' in file:return name
        raise ValueError(file)
    if code=="R3330" and "test" in file:return 'test'
    return None

def allocate(groups, labels, weights, rng):
    order = rng.permutation(len(groups))
    cuts = np.rint(np.cumsum(weights)*len(groups)).astype(int)
    out={}
    for label,orders in zip(labels,np.split(order,cuts[:-1])):
        for idx in orders:
            for key in groups[idx]:out[key]=label
    return out

def build_manifest(data):
    manifest={}
    for ri,code in enumerate(ROBOTS):
        groups=components(data[code]); kinds={}; remaining=[]; group_map={}
        for gi,group in enumerate(groups):
            for key in group:group_map[key]=gi
            fixed={fixed_rule(code,key) for key in group}
            fixed.discard(None)
            if not fixed:
                remaining.append(group);continue
            priority=next(label for label in ('test','extra','development','pool') if label in fixed)
            for key in group:
                kinds[key] = priority if fixed_rule(code,key)==priority else 'quarantine'
        labels,weights=(['pool','development','calibration'],[.75,.125,.125]) if code=='R3330' else (['pool','development','calibration','test'],[.60,.15,.10,.15])
        kinds.update(allocate(remaining,labels,weights,np.random.default_rng(20261118+ri)))
        part={label:sorted(k for k,v in kinds.items() if v==label) for label in set(kinds.values())}
        supports={}
        for seed in SEEDS:
            available=part['pool']; group_keys=sorted(set(group_map[k] for k in available))
            by_group=defaultdict(list)
            for k in available:by_group[group_map[k]].append(k)
            rng=np.random.default_rng(seed); order=[]
            shuffled=[list(rng.permutation(by_group[group_keys[i]])) for i in rng.permutation(len(group_keys))]
            for j in range(max(map(len,shuffled))):
                order.extend(g[j] for g in shuffled if len(g)>j)
            supports[str(seed)]=list(order[:max(BUDGETS)])
        manifest[code]={'partitions':part,'group_id':group_map,'support_order':supports}
    return manifest

def frozen_manifest():
    return json.loads((BASE/'manifest.json').read_text())['robots']

def empty():
    return {'value':None,'observed_mask':0}

def ur_structure():
    """Standard D-H frames from Table 1 except axis 5 sign corrected against commanded TCP."""
    names=['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
    frames=[]
    for i,(d,a,alpha) in enumerate(zip([.089159,0,0,.10915,.09465,.0823],[0,-.425,-.39225,0,0,0],[90,0,0,90,-90,0])):
        rest=np.eye(4);rest[:3,:3]=Rotation.from_euler('x',alpha,degrees=True).as_matrix();rest[:3,3]=[a,0,d]
        frames.append({'name':names[i],'parent_body':f'/ur5_dh/link{i}', 'child_body':f'/ur5_dh/link{i+1}','axis_in_joint_frame':[0,0,1],'parent_to_joint_matrix_m':np.eye(4).tolist(),'child_to_joint_matrix_m':np.linalg.inv(rest).tolist()})
    return {'robot_model':'ur5','arm_joint_names':names,'joint_frames':frames,'joint_limits_deg':[[-360,360]]*6,'root_body_to_base_matrix_m':np.eye(4).tolist(),'last_body_to_tcp_matrix_m':np.eye(4).tolist(),'tcp_definition':'nominal DH flange centre, first-paper methods','reach_reference_mm':1018.20248612,'rated_payload_kg':5.0,'geometry_available':True}

def task_input(code, support_ids, query_ids, records):
    robot=ur_structure() if code=='UR5' else {'robot_model':{'R2700':'kr210_r2700_2','R3100':'kr210_r3100','R3330':'kr240_r3330'}[code],'arm_joint_names':[f'A{i}' for i in range(1,7)],'joint_frames':[],'geometry_available':False,'rated_payload_kg':240 if code=='R3330' else 210, 'reach_reference_mm':{'R2700':2700.,'R3100':3100.,'R3330':3330.}[code]}
    coordinates={'output_frame':'base','units':{'position':'mm','angle':'deg','structure_matrix_translation':'m','compliance':'rad/(N*m)'},'scene_frame':{'datum':'actual robot base'},'nominal_base_position_mm':[0.,0.,0.],'nominal_base_orientation_wxyz':[1.,0.,0.,0.]}
    scene={'robot_nominal':robot,'coordinate_system':coordinates,'fixed_auxiliary_joint_positions_rad':{},'installation_translation_mm':empty(),'installation_rotation_wxyz':empty(),'joint_offset_deg':empty(),'joint_compliance_rad_per_nm':empty()}
    load_groups={}
    def one(k,i,support):
        r=records[k]
        rot=Rotation.from_rotvec(r['rotvec']).as_quat()[[3,0,1,2]].tolist() if r['rotvec'] is not None else [1.,0.,0.,0.]
        token=f'local_{i}'
        load_groups[token]={'mass_kg':empty(),'com_flange_mm':empty()}
        value={'command_joint_deg':r['q'].tolist(),'target_pose':{'position_mm':r['p'].tolist(),'orientation_wxyz':rot,'orientation_available':r['rotvec'] is not None},'load_group':token}
        if support:
            for fld in ('actual_orientation_wxyz','joint_feedback_deg','measurement_method','measurement_precision_mm','data_quality','repeat_index','batch_token'):
                value[fld]=empty()
            value['total_position_error_mm']=r['y'].tolist()
        return value
    supports=[one(k,i,True) for i,k in enumerate(support_ids)]
    queries=[one(k,i+len(supports),False) for i,k in enumerate(query_ids)]
    return {'scene':scene,'load_groups':load_groups,'support':supports,'query':queries}

def metrics(y,pred):
    diff=np.asarray(y)-np.asarray(pred)
    norm=np.linalg.norm(diff,axis=-1)
    return {'mae_xyz':np.mean(abs(diff),axis=0).tolist(),'rmse_xyz':np.sqrt(np.mean(diff**2,axis=0)).tolist(),'macro_mae':float(np.mean(abs(diff))),'vector_rmse':float(np.sqrt(np.mean(norm**2))),'p95_norm':float(np.quantile(norm,0.95))}

if __name__=='__main__':
    raw=read_records()
    robots=build_manifest(raw)
    manifest={'hashes':{p.relative_to(RAW).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(RAW.rglob('*.csv'))},'robots':robots,'support_rng':'numpy PCG64','split_seed':20261118}
    serial=json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=1)+'\n'
    dest=BASE/'manifest.json'
    if dest.exists() and dest.read_text()!=serial:raise RuntimeError('Existing split mismatch. Review in a new version.')
    dest.write_text(serial)
    for code, info in robots.items():
        print(code,len(raw[code]),{k:len(v) for k,v in info['partitions'].items()},'distinct_groups',len(set(info['group_id'].values())))
