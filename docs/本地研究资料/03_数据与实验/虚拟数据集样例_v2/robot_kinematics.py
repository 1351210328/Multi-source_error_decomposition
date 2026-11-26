"""USD-derived six-axis kinematics; meters and radians internally."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics

ASSET_ROOT = Path(r'E:\IsaacSim\Assets\Isaac\6.0\Isaac\Robots')
MODELS = [
    ('ur5', 'UR5', 'UniversalRobots/ur5/ur5.usd', 5, 'small', [0,-70,90,-110,-80,0], [100,30,35,40,30,100]),
    ('ur20', 'UR20', 'UniversalRobots/ur20/ur20.usd', 20, 'medium', [0,-70,90,-110,-80,0], [100,30,35,40,30,100]),
    ('fanuc_crx10ia', 'FANUC CRX-10iA', 'Fanuc/crx10ia/crx10ia.usd', 10, 'medium', [0,25,100,0,45,0], [100,35,40,100,35,100]),
    ('fanuc_m710ic50', 'FANUC M-710iC/50', 'Fanuc/m710ic_50/m710ic_50.usd', 50, 'large', [0,15,65,0,45,0], [100,35,40,100,35,100]),
    ('denso_cobotta_pro1300', 'DENSO COBOTTA PRO 1300', 'Denso/CobottaPro1300/cobotta_pro_1300.usd', 12, 'medium', [0,25,55,0,45,0], [100,35,40,100,35,100]),
    ('kawasaki_rs080n', 'Kawasaki RS080N', 'Kawasaki/RS080N/rs080n_onrobot_rg2.usd', 80, 'large', [0,25,-55,0,45,0], [100,35,40,100,35,100]),
    ('kuka_kr210_l150', 'KUKA KR210 L150', 'Kuka/KR210_L150/kr210_l150.usd', 150, 'large', [0,20,-75,0,45,0], [100,25,40,100,35,100]),
    ('fanuc_m900ib280', 'FANUC M-900iB/280', 'Fanuc/m900ib280/m900ib280.usd', 280, 'large', [0,0,0,0,45,0], [100,35,35,100,35,100]),
]

def transform(p=(0,0,0), r=None):
    t = np.eye(4); t[:3,3] = p
    if r is not None: t[:3,:3] = r
    return t

def gf_transform(m):
    return np.asarray(m, dtype=float).T.copy()

def joint_frame(j, side):
    p = getattr(j, f'GetLocalPos{side}Attr')().Get()
    q = getattr(j, f'GetLocalRot{side}Attr')().Get()
    return transform(np.array(p), Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix())

def quaternion_wxyz(r):
    q = Rotation.from_matrix(r).as_quat()
    if q[3] < 0: q = -q
    return q[[3,0,1,2]]

class Robot:
    def __init__(self, spec):
        self.key,self.label,self.relative,self.rating,self.size,self.center_deg,self.span_deg = spec
        self.path = ASSET_ROOT / self.relative
        self.stage = Usd.Stage.Open(str(self.path))
        self.root = str(self.stage.GetDefaultPrim().GetPath())
        cache = UsdGeom.XformCache()
        joints = [UsdPhysics.Joint(p) for p in self.stage.Traverse() if p.IsA(UsdPhysics.Joint)]
        root_joint = next(j for j in joints if j.GetPrim().GetName() == 'root_joint')
        self.base_path = str(root_joint.GetBody1Rel().GetTargets()[0])
        self.base_initial = gf_transform(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.base_path)))
        if self.key.startswith('ur'):
            names = ['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint']
            tcp_suffix = '/wrist_3_link/flange'
        elif self.key.startswith('fanuc'):
            names = [f'J{i}' for i in range(1,7)]; tcp_suffix = '/J6_link/flange'
        elif self.key.startswith('denso'):
            names = [f'joint_{i}' for i in range(1,7)]; tcp_suffix = None
        elif self.key.startswith('kawasaki'):
            names = [f'joint{i}' for i in range(1,7)]; tcp_suffix = None
        else:
            names = [f'joint_a{i}' for i in range(1,7)]; tcp_suffix = '/tool0'
        self.names = names
        self.arm = [next(j for j in joints if j.GetPrim().GetName() == name) for name in names]
        self.chain = []
        current = self.base_path
        for arm in self.arm:
            parent = str(arm.GetBody0Rel().GetTargets()[0])
            while current != parent:
                fixed = next(j for j in joints if j.GetPrim().IsA(UsdPhysics.FixedJoint)
                             and j.GetBody0Rel().GetTargets() and str(j.GetBody0Rel().GetTargets()[0]) == current
                             and (str(j.GetBody1Rel().GetTargets()[0]) == parent))
                self.chain.append((fixed, None)); current = str(fixed.GetBody1Rel().GetTargets()[0])
            self.chain.append((arm, names.index(arm.GetPrim().GetName())))
            current = str(arm.GetBody1Rel().GetTargets()[0])
        self.last_path = current; self.last_name = current.rsplit('/',1)[-1]
        last_world = gf_transform(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(current)))
        if tcp_suffix:
            self.tcp_path = self.root + tcp_suffix
            tcp_world = gf_transform(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.tcp_path)))
            self.last_to_tcp = np.linalg.inv(last_world) @ tcp_world
        else:
            fixed_name = 'joint_tcp_fixed' if self.key.startswith('denso') else 'rs080n2rg2'
            fixed = next(j for j in joints if j.GetPrim().GetName() == fixed_name)
            self.last_to_tcp = joint_frame(fixed,0)
            self.tcp_path = 'parent_joint_frame:' + str(fixed.GetPath())
        self.frames = [(joint_frame(j,0), np.linalg.inv(joint_frame(j,1)), idx,
                        np.eye(3)['XYZ'.index(str(UsdPhysics.RevoluteJoint(j).GetAxisAttr().Get()))] if idx is not None else None)
                       for j,idx in self.chain]
        self.limits = np.array([[UsdPhysics.RevoluteJoint(j).GetLowerLimitAttr().Get(),
                                 UsdPhysics.RevoluteJoint(j).GetUpperLimitAttr().Get()] for j in self.arm],float)
        self.center = np.deg2rad(np.clip(self.center_deg,self.limits[:,0]+2,self.limits[:,1]-2))
        # Reference length is sampled from asset kinematics, not a certified manufacturer reach.
        rng = np.random.default_rng(510)
        probes = np.deg2rad(rng.uniform(np.maximum(self.limits[:,0],-180),np.minimum(self.limits[:,1],180),size=(2500,6)))
        self.reach = max(np.linalg.norm(self.fk(q)[0][:3,3]) for q in probes)

    def fk(self, q):
        t = np.eye(4); origins=[]; axes=[]
        for a,b,idx,axis in self.frames:
            t = t @ a
            if idx is not None:
                origins.append(t[:3,3].copy()); axes.append(t[:3,:3] @ axis)
                t = t @ transform(r=Rotation.from_rotvec(axis*q[idx]).as_matrix())
            t = t @ b
        return t @ self.last_to_tcp, np.array(origins), np.array(axes)

    def torque(self, q, mass, base_rotation):
        t,origins,axes = self.fk(q)
        com = t[:3,3] + t[:3,:3] @ np.array([0,0,.05])
        jac = np.cross(axes,com-origins).T
        return jac.T @ (mass * base_rotation.T @ np.array([0,0,-9.81]))

    def metadata(self):
        t,o,axes = self.fk(np.zeros(6))
        distances = np.linalg.norm(np.diff(np.vstack([np.zeros(3),o]),axis=0),axis=1)*1000
        frames=[]
        for j,idx in self.chain:
            frames.append({'name':j.GetPrim().GetName(),'arm_joint_index':None if idx is None else idx+1,
                'parent_body':str(j.GetBody0Rel().GetTargets()[0]),'child_body':str(j.GetBody1Rel().GetTargets()[0]),
                'parent_to_joint_matrix_m':joint_frame(j,0).tolist(),'child_to_joint_matrix_m':joint_frame(j,1).tolist()})
        return {'robot_model':self.key,'display_name':self.label,'asset_path':str(self.path),
            'asset_sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),'asset_pack':'Isaac 6.0 local',
            'rated_payload_kg':self.rating,'rated_payload_note':'UR20 uses conservative 20 kg baseline; values define sampling limits, not a load-envelope certification.',
            'manufacturer_robot_mass_kg':None,'reach_reference_mm':self.reach*1000,'reach_reference_definition':'maximum base-origin to TCP distance among 2500 reproducible joint-limit samples',
            'arm_joint_names':self.names,'joint_limits_deg':self.limits.tolist(),
            'joint_origins_at_zero_mm':(o*1000).tolist(),'joint_axes_at_zero':axes.tolist(),
            'joint_origin_distances_mm':distances.tolist(),'distance_definition':'at zero joint angles: base origin to joint 1, then joint i-1 origin to joint i origin; not a vendor link-length table',
            'joint_frames':frames,'last_body_to_tcp_matrix_m':self.last_to_tcp.tolist(),'tcp_definition':self.tcp_path,
            'base_body':self.base_path,'auxiliary_treatment':'gripper DOFs held at initial values; M900 counterbalance closure joint P2_01 disabled in session overlay; no counterbalance dynamics labels',
            'payload_mass_levels_kg':(self.rating*np.array([0,.1,.25,.4,.5])).tolist()}
