"""Materialize the frozen main generator and native prequalification helpers under this study."""
from pathlib import Path
import ast
import hashlib
import json

H=Path(__file__).resolve().parent
R=H.parent
O=R.parent

def main():
    changes={}
    for name in ('generate_world.py','isaac_robot.py','pose_sampler.py','independent.py','world_arrays.py','world_datum.py','hulls.py','wrist.py','world_production.py'):
        src=R/'generation/native'/name
        code=src.read_text()
        if name=='hulls.py':
            before="ROOT=Path(__file__).resolve().parents[3]/'production'\nsys.path.insert(0,str(ROOT/'third_party/fcl'))"
            after="SHARED=Path(__file__).resolve().parents[3]/'production'\nROOT=Path(__file__).resolve().parents[1]/'qualification'\nsys.path.insert(0,str(SHARED/'third_party/fcl'))"
            assert code.count(before)==1
            code=code.replace(before,after)
        (H/'native'/name).write_text(code)
        changes[str(src.relative_to(O))]=hashlib.sha256(src.read_bytes()).hexdigest()
    def functions(src,names):
        body=src.read_text()
        changes[str(src.relative_to(O))]=hashlib.sha256(src.read_bytes()).hexdigest()
        selected={n.name:ast.get_source_segment(body,n) for n in ast.parse(body).body if isinstance(n,ast.FunctionDef) and n.name in names}
        return '\n\n'.join(selected[k] for k in names)
    src=O/'production/v016_geometry/isaac_robot.py'
    (H/'qualification/probe_robot.py').write_bytes(src.read_bytes())
    changes[str(src.relative_to(O))]=hashlib.sha256(src.read_bytes()).hexdigest()
    capture=functions(O/'production/v016_geometry/capture.py',('transforms','hulls','capture'))
    native=functions(R/'generation/native/generate_world.py',('check_native',))
    header="""from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from omni.physx import get_physx_cooking_interface
from pxr import UsdGeom, UsdPhysics, PhysicsSchemaTools
from probe_robot import IsaacRobot,usd_matrix,matrix
root=Path(__file__).resolve().parent
"""
    (H/'qualification/native_checks.py').write_text(header+'\n'+capture+'\n\n'+native+'\n')
    (H/'upstream.json').write_text(json.dumps(changes,indent=2)+'\n')

if __name__=='__main__':main()
