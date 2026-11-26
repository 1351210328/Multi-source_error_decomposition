"""Independent CSV/geometry/statistical checks; does not launch Isaac Sim."""
import argparse, csv, hashlib, json, re, itertools
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--original-hashes',type=Path);args=parser.parse_args();folder=args.folder
summary=json.loads((folder/'generation_summary.json').read_text(encoding='utf-8'))
models=json.loads((folder/'robot_models.json').read_text(encoding='utf-8'))
axes='xyz';sources=['installation','joint','payload','unknown'];all_ids=set();z_all=[];out=[]
maxima={'position_closure_mm':0.,'orientation_closure_deg':0.,'field_reconstruction_mm':0.,
        'nominal_scene_geometry_mm':0.,'actual_scene_geometry_mm':0.,'static_equilibrium_rad':0.,
        'source_geometry_position_mm':0.,'source_geometry_orientation_deg':0.}

def fk(model,q):
    t=np.eye(4);origins=[];directions=[]
    for f in model['joint_frames']:
        t=t @ np.array(f['parent_to_joint_matrix_m']);i=f['arm_joint_index']
        if i is not None:
            # Recover local rotation axis from its declared zero-pose base direction.
            local=axis_local[model['robot_model']][i-1]
            origins.append(t[:3,3].copy());directions.append(t[:3,:3] @ local)
            rot=np.eye(4);rot[:3,:3]=R.from_rotvec(local*q[i-1]).as_matrix();t=t @ rot
        t=t @ np.linalg.inv(np.array(f['child_to_joint_matrix_m']))
    return t @ np.array(model['last_body_to_tcp_matrix_m']),np.array(origins),np.array(directions)

# Derive each local joint axis independently from the complete zero-pose chain.
axis_local={}
for key,model in models.items():
    t=np.eye(4);local=[]
    for f in model['joint_frames']:
        t=t @ np.array(f['parent_to_joint_matrix_m']);i=f['arm_joint_index']
        if i is not None: local.append(t[:3,:3].T @ np.array(model['joint_axes_at_zero'][i-1]))
        t=t @ np.linalg.inv(np.array(f['child_to_joint_matrix_m']))
    axis_local[key]=local

def field_values(f,p,rot,mass_ratio):
    delta=np.array(f['center_position_scene_mm'])-p
    dot=np.array(f['center_quaternion_xyzw']) @ R.from_matrix(rot).as_quat()
    b=np.exp(-np.sum(delta**2,axis=1)/(2*np.array(f['position_width_mm'])**2)
             -(1-dot**2)/(2*np.array(f['orientation_width'])**2))
    mean=np.array(f['mean_amplitude_mm'])*np.tanh(b @ np.array(f['mean_weights'])/(b.sum()+.15)+np.array(f['mean_bias'])+mass_ratio*np.array(f['mean_mass_weights']))
    s=b @ np.array(f['std_weights'])/(b.sum()+.15)+np.array(f['std_bias'])+mass_ratio*np.array(f['std_mass_weights'])
    low,high=f['eigen_std_bounds_mm'];std=low+(high-low)/(1+np.exp(-s));q=np.array(f['covariance_eigenvectors_scene'])
    return mean,(q*std**2) @ q.T,q @ np.diag(std)

assert summary['scene_count']==10 and summary['total_rows']==50000
files=sorted((folder/'data').glob('*.csv'));assert len(files)==10
documented=[]
documentation_root=Path(__file__).resolve().parent.parent
doc=(documentation_root/'02_虚拟数据字段与标注规范.md').read_text(encoding='utf-8')
for p in re.findall(r'^\| `([^`]+)` \|',doc,re.M):
    match=re.search(r'\{([^}]+)\}',p)
    if match:
        choices=[str(i) for i in range(1,7)] if match[1]=='1..6' else match[1].split(',')
        documented.extend(p[:match.start()]+c+p[match.end():] for c in choices)
    else: documented.append(p)

for path in files:
    assert path.read_bytes().isascii()
    cfg=json.loads((folder/'scenes'/f'{path.stem}.json').read_text(encoding='utf-8'));model=models[cfg['robot_model']]
    with path.open(encoding='ascii',newline='') as file:
        reader=csv.DictReader(file);headers=reader.fieldnames;rows=list(reader)
    assert set(headers)==set(documented),(set(headers)-set(documented),set(documented)-set(headers))
    assert len(rows)==5000 and len(headers)==len(set(headers))
    textcols=['sample_id','scene_id','robot_model','pose_id','pose_group'];numeric=[h for h in headers if h not in textcols]
    a={h:np.array([float(row[h]) for row in rows]) for h in numeric}
    assert all(np.isfinite(v).all() for v in a.values())
    def v(prefix,suffix='',ax=axes): return np.column_stack([a[f'{prefix}_{i}{suffix}'] for i in ax])
    ids={r['sample_id'] for r in rows};assert len(ids)==5000 and not (ids & all_ids);all_ids.update(ids)
    assert {r['scene_id'] for r in rows}=={cfg['scene_id']};assert {r['robot_model'] for r in rows}=={cfg['robot_model']}
    assert len({r['pose_id'] for r in rows})==200
    assert {g:sum(r['pose_group']==g for r in rows)//25 for g in ['workspace','local','heldout_region']}=={'workspace':120,'local':50,'heldout_region':30}
    assert np.allclose(sorted(set(a['payload_mass_kg'])),cfg['payload_mass_levels_kg'],rtol=0,atol=1e-12)
    assert np.array_equal(a['repeat_id'],np.tile(np.arange(1,6),1000))
    assert np.allclose(a['payload_mass_kg'].reshape(200,5,5),np.array(cfg['payload_mass_levels_kg'])[None,:,None],rtol=0,atol=1e-12)
    assert np.array_equal(v('payload_com','_mm'),np.tile([0,0,50],(5000,1)))
    qideal=v('joint_angle_ideal','_deg',range(1,7));qactual=v('joint_angle_actual','_deg',range(1,7))
    assert np.max(np.ptp(qideal.reshape(200,25,6),axis=1))==0
    assert np.all(qactual>=np.array(model['joint_limits_deg'])[:,0]) and np.all(qactual<=np.array(model['joint_limits_deg'])[:,1])
    for prefix,suffix,ax in [('installation_translation','_mm',axes),('installation_euler','_deg',['rx','ry','rz']),('joint_offset','_deg',range(1,7))]:
        assert np.max(np.ptp(v(prefix,suffix,ax),axis=0))==0
    pi=v('tcp_position_ideal','_mm');pr=v('tcp_position_actual_raw','_mm');pa=v('tcp_position_actual','_mm')
    pt=v('position_error_total','_mm');rt=v('orientation_error_total','_deg')
    maxima['position_closure_mm']=max(maxima['position_closure_mm'],float(np.max(np.abs(pa-pi-pt))),float(np.max(np.abs(sum(v('position_error_'+s,'_mm') for s in sources)-pt))),float(np.max(np.abs(pa-pr-v('position_error_unknown','_mm')))))
    maxima['orientation_closure_deg']=max(maxima['orientation_closure_deg'],float(np.max(np.abs(sum(v('orientation_error_'+s,'_deg') for s in sources)-rt))))
    assert np.max(np.abs(v('orientation_error_unknown','_deg')))==0
    rotations={}
    for state in ['ideal','actual']:
        quat=v('tcp_quaternion_'+state,ax=['w','x','y','z']);assert np.max(np.abs(np.linalg.norm(quat,axis=1)-1))<1e-10 and np.min(quat[:,0])>=0
        rot=R.from_quat(quat[:,[1,2,3,0]]);rotations[state]=rot
        euler=R.from_euler('xyz',v('tcp_euler_'+state,'_deg',['rx','ry','rz']),degrees=True)
        assert np.max((rot.inv()*euler).magnitude())<1e-9
    assert np.max(np.abs((rotations['actual']*rotations['ideal'].inv()).as_rotvec(degrees=True)-rt))<1e-7
    assert np.max(np.abs(np.linalg.norm(pt,axis=1)-a['position_error_total_norm_mm']))<1e-7
    assert np.max(np.abs(np.linalg.norm(rt,axis=1)-a['orientation_error_total_norm_deg']))<1e-8
    invariant=[h for h in numeric if h!='repeat_id' and not h.startswith(('tcp_position_actual_x','tcp_position_actual_y','tcp_position_actual_z','position_error_total','position_error_unknown'))]
    assert all(np.max(np.ptp(a[h].reshape(1000,5),axis=1))==0 for h in invariant)
    noise=v('position_error_unknown','_mm');mu=v('unknown_mean','_mm');rng=np.random.default_rng(cfg['noise_seed'])
    nominal=np.eye(4);nominal[:3,:3]=R.from_quat(np.array(cfg['nominal_base_quaternion_wxyz'])[[1,2,3,0]]).as_matrix();nominal[:3,3]=np.array(cfg['nominal_base_position_scene_mm'])/1000
    actual=nominal.copy();actual[:3,:3]=R.from_euler('xyz',cfg['installation_euler_scene_deg'],degrees=True).as_matrix() @ nominal[:3,:3];actual[:3,3]+=np.array(cfg['installation_translation_scene_mm'])/1000
    for start in range(0,5000,5):
        c=np.array([[a['unknown_cov_xx_mm2'][start],a['unknown_cov_xy_mm2'][start],a['unknown_cov_xz_mm2'][start]],
                    [a['unknown_cov_xy_mm2'][start],a['unknown_cov_yy_mm2'][start],a['unknown_cov_yz_mm2'][start]],
                    [a['unknown_cov_xz_mm2'][start],a['unknown_cov_yz_mm2'][start],a['unknown_cov_zz_mm2'][start]]])
        assert np.linalg.eigvalsh(c).min()>0
        fm,fc,l=field_values(cfg['unknown_field'],pi[start],rotations['ideal'][start].as_matrix(),a['payload_mass_kg'][start]/model['rated_payload_kg'])
        maxima['field_reconstruction_mm']=max(maxima['field_reconstruction_mm'],float(np.max(np.abs(fm-mu[start]))))
        assert np.max(np.abs(fc-c))<1e-10
        expected=fm+rng.normal(size=(5,3)) @ l.T
        assert np.max(np.abs(expected-noise[start:start+5]))<1e-7
        z_all.extend(np.linalg.solve(np.linalg.cholesky(c),(noise[start:start+5]-mu[start]).T).T)
        assert np.unique(noise[start:start+5],axis=0).shape[0]==5
        if start%125<25:
            ti,_,_=fk(model,np.deg2rad(qideal[start]));ta,o,axis=fk(model,np.deg2rad(qactual[start]))
            erri=np.linalg.norm((nominal @ ti)[:3,3]*1000-pi[start]);erra=np.linalg.norm((actual @ ta)[:3,3]*1000-pr[start])
            maxima['nominal_scene_geometry_mm']=max(maxima['nominal_scene_geometry_mm'],float(erri));maxima['actual_scene_geometry_mm']=max(maxima['actual_scene_geometry_mm'],float(erra))
            com=ta[:3,3]+ta[:3,:3] @ [0,0,.05];jac=np.cross(axis,com-o).T
            dq=np.array(cfg['joint_compliance_rad_per_nm'])*(jac.T @ (a['payload_mass_kg'][start]*actual[:3,:3].T @ [0,0,-9.81]))
            residual=np.deg2rad(qactual[start]-qideal[start]-np.array(cfg['joint_offset_deg']))-dq
            maxima['static_equilibrium_rad']=max(maxima['static_equilibrium_rad'],float(np.max(np.abs(residual))))
            if start%1000<25:
                counterfactual=[]
                for mask in range(8):
                    base=actual if mask&1 else nominal
                    bias=np.deg2rad(cfg['joint_offset_deg']) if mask&2 else np.zeros(6)
                    mass=a['payload_mass_kg'][start] if mask&4 else 0
                    command=np.deg2rad(qideal[start]);q=command+bias
                    for _ in range(30):
                        t0,o0,ax0=fk(model,q);c0=t0[:3,3]+t0[:3,:3] @ [0,0,.05]
                        j0=np.cross(ax0,c0-o0).T
                        new=command+bias+np.array(cfg['joint_compliance_rad_per_nm'])*(j0.T @ (mass*base[:3,:3].T @ [0,0,-9.81]))
                        if np.max(np.abs(new-q))<1e-12: q=new;break
                        q=new
                    counterfactual.append(base @ fk(model,q.astype(np.float32).astype(float))[0])
                p=np.array([t[:3,3]*1000 for t in counterfactual]);rr=np.array([R.from_matrix(t[:3,:3] @ counterfactual[0][:3,:3].T).as_rotvec(degrees=True) for t in counterfactual])
                contributions_p=np.zeros((3,3));contributions_r=np.zeros((3,3))
                for order in itertools.permutations(range(3)):
                    old=0
                    for source in order:
                        new=old | (1<<source)
                        contributions_p[source]+=(p[new]-p[old])/6
                        contributions_r[source]+=(rr[new]-rr[old])/6;old=new
                for i,source in enumerate(sources[:3]):
                    maxima['source_geometry_position_mm']=max(maxima['source_geometry_position_mm'],float(np.max(np.abs(contributions_p[i]-v('position_error_'+source,'_mm')[start]))))
                    maxima['source_geometry_orientation_deg']=max(maxima['source_geometry_orientation_deg'],float(np.max(np.abs(contributions_r[i]-v('orientation_error_'+source,'_deg')[start]))))
    assert np.max(np.ptp(mu[::25],axis=0))>1e-4
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['data_sha256']
    out.append({'csv':path.name,'rows':len(rows),'columns':len(headers),'unique_poses':200,
                'mass_levels_kg':sorted(set(a['payload_mass_kg'])),'max_total_position_error_mm':float(a['position_error_total_norm_mm'].max())})

assert maxima['position_closure_mm']<1e-7 and maxima['orientation_closure_deg']<1e-8
assert maxima['nominal_scene_geometry_mm']<.03 and maxima['actual_scene_geometry_mm']<.03
assert maxima['source_geometry_position_mm']<.01 and maxima['source_geometry_orientation_deg']<.001
assert maxima['static_equilibrium_rad']<3e-7 and maxima['field_reconstruction_mm']<1e-8
z=np.array(z_all);assert np.max(np.abs(z.mean(0)))<.03 and np.max(np.abs(np.cov(z.T)-np.eye(3)))<.04
(folder/'validation_summary.json').write_text('{"status":"checking_documentation_links"}\n',encoding='utf-8')
links=0
for path in documentation_root.rglob('*.md'):
    for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
        if '://' not in target:
            assert (path.parent/target.split('#')[0]).exists(),(path,target)
            links+=1
unchanged=None
if args.original_hashes:
    original=json.loads(args.original_hashes.read_text(encoding='utf-8-sig'))
    assert all(hashlib.sha256(Path(x['Path']).read_bytes()).hexdigest().upper()==x['SHA256'] for x in original)
    unchanged=len(original)
result={'status':'passed','scene_count':len(files),'total_rows':len(all_ids),'datasets':out,
        'maximum_residuals':maxima,'standardized_noise_mean':z.mean(0).tolist(),'standardized_noise_covariance':np.cov(z.T).tolist(),
        'documentation_links_checked':links,'original_files_unchanged':unchanged}
(folder/'validation_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=True)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2,ensure_ascii=True))
