"""Historical migration of the development pilot to the final surveyed world datum."""
from pathlib import Path
from subprocess import run
import sys
H=Path(__file__).resolve().parent
N=H/'native'
def change(p,old,new):
    s=p.read_text()
    if old not in s:raise ValueError((p,old))
    p.write_text(s.replace(old,new))
conv=N/'convert_source.py'
more=r"""replace("nominal=matrix([1.2+.15*(index%3),-.4+.2*(index%2),.65],R.from_euler('z',15+11*(index%5),degrees=True).as_matrix())","nominal=np.eye(4)")
replace('from world_arrays import WorldArrays', 'from world_arrays import WorldArrays\nfrom world_datum import FLOOR_WORLD_Z_M,MINIMUM_TCP_WORLD_Z_M,MINIMUM_LINK_WORLD_Z_M')
replace('floor=t[2,3]<.03 or np.min(bodies[:,2])<.015','floor=t[2,3]<MINIMUM_TCP_WORLD_Z_M or np.min(bodies[:,2])<MINIMUM_LINK_WORLD_Z_M')
replace("'datum':'workstation','up_axis'", "'datum':'workstation nominal mounting origin and axes','floor_world_z_m':FLOOR_WORLD_Z_M,'up_axis'")
"""
change(conv,"(h/'generate_world.py').write_text(s)",more+"(h/'generate_world.py').write_text(s)")
run([sys.executable,str(conv)],check=True)
ref='from world_datum import FLOOR_WORLD_Z_M,MINIMUM_TCP_WORLD_Z_M,MINIMUM_LINK_WORLD_Z_M'
ps=N/'pose_sampler.py';ind=N/'independent.py'
for p in [ps,ind]:change(p,'import numpy as np','import numpy as np\n'+ref)
change(ps,'<.03','<MINIMUM_TCP_WORLD_Z_M')
change(ps,'<.015','<MINIMUM_LINK_WORLD_Z_M')
change(ps,'minimum_tcp_scene_z_mm=30,minimum_body_origin_scene_z_mm=15','floor_scene_z_mm=FLOOR_WORLD_Z_M*1000,minimum_tcp_scene_z_mm=MINIMUM_TCP_WORLD_Z_M*1000,minimum_body_origin_scene_z_mm=MINIMUM_LINK_WORLD_Z_M*1000')
change(ind,'min_link<.015-1e-6 or min_tcp<.03-1e-6','min_link<MINIMUM_LINK_WORLD_Z_M-1e-6 or min_tcp<MINIMUM_TCP_WORLD_Z_M-1e-6')
change(ind,'minimum_link_origin_height_m=min_link,minimum_tcp_height_m=min_tcp','floor_world_z_m=FLOOR_WORLD_Z_M,minimum_link_origin_world_z_m=min_link,minimum_tcp_world_z_m=min_tcp,minimum_link_origin_clearance_m=min_link-FLOOR_WORLD_Z_M,minimum_tcp_clearance_m=min_tcp-FLOOR_WORLD_Z_M')
change(H/'README.md','命令 TCP 的世界姿态和机械臂在工位内的名义朝向仍然存在。','名义机器人基座与固定工位世界系原点和方向完全重合，实际基座在世界中的位置即安装平移量。地板的世界高度为 −650 mm，筛选时 TCP 与连杆参考点到地板须分别至少 30 mm 和 15 mm。')
change(H/'audit_dataset.py',"    with (H/'data'/(sid+'.csv')).open() as st:", """    assert cfg['nominal_base_position_scene_mm']==[0,0,0] and cfg['nominal_base_quaternion_wxyz']==[1,0,0,0]
    assert cfg['scene_frame']['floor_world_z_m']==-0.65
    with (H/'data'/(sid+'.csv')).open() as st:""")

