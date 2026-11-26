"""Materialize support-only KUKA benchmark with the original registered Transformer."""
from pathlib import Path
root=Path(__file__).resolve().parent
src=(root.parent/'v001'/'gtpn.py').read_text()
a=src.index('from baselines import dh')
b=src.index('class GTPN')
src=src[:a]+'''from real_data import describe, flange_fk, task_input

def vector_input(q, chain, offset):
    q=np.atleast_2d(q); n=len(q)
    offsets=[np.zeros(6)]
    for joint in range(6):
        offsets.extend(np.eye(6)[joint]*shift for shift in (-2,-1,1,2))
    limits=np.array(chain.fields["joint_limits_deg"])
    grid=np.clip(q[:,None,:]+np.array(offsets)[None,:,:],limits[:,0],limits[:,1])
    T=flange_fk(grid.reshape(-1,6),chain)
    position=(T[:,:3,3]+T[:,:3,:3]@offset).reshape(n,25,3)
    return np.deg2rad(q).astype("float32"),position.astype("float32")

'''+src[b:]
src=src.replace('def run(seed,count,epochs,out):','def run(code,seed,count,epochs,out):')
src=src.replace("raw=read_records()['UR5'];manifest=frozen_manifest()['UR5']","raw=read_records()[code];manifest=frozen_manifest()[code]")
src=src.replace('    def pack(keys):','    chain=describe(code)\n    offset=np.array(task_input(code,ids,[],raw)["scene"]["robot_nominal"]["flange_to_tcp_m"])\n    def pack(keys):').replace('vector_input(np.array([raw[i][\'q\'] for i in keys]))','vector_input(np.array([raw[i][\'q\'] for i in keys]),chain,offset)')
src=src.replace("'geometry_sha256':hashlib.sha256((BASE/'baselines.py').read_bytes()).hexdigest()","'geometry_sha256':hashlib.sha256((BASE/'real_data.py').read_bytes()).hexdigest(),'robot':code,'flange_to_tcp_m':offset.tolist(),'kuka_xacro_sha256':chain.fields['kinematic_source_sha256']")
src=src.replace("'UR5 fifth twist -90 as corroborated by commanded positions'","'public KUKA nominal chain matched to command positions; R3330 offset obtained from support commands'")
src=src.replace("p.add_argument('--seed'","p.add_argument('--robot',choices=['R2700','R3100','R3330'],required=True);p.add_argument('--seed'").replace('run(a.seed,a.budget','run(a.robot,a.seed,a.budget')
(root/'gtpn.py').write_text(src)
