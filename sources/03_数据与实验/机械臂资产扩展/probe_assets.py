"""Basic native PhysX admission probe; it does not generate labelled scenes.

Run with Isaac Sim python.bat. The original assets and v4 data are read-only.
Passing this probe does not establish payload, collision, TCP or label replay.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', nargs='*')
    parser.add_argument('--poses', type=int, default=8)
    args = parser.parse_args()
    if args.poses < 2:
        parser.error('At least two native joint probes are required')
    if args.output.exists():
        parser.error('Choose a new report path')
    return args


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    args = arguments()
    registry = json.loads(args.registry.read_text(encoding='utf-8-sig'))
    models = registry['models']
    if args.models:
        wanted = set(args.models)
        models = [m for m in models if m['key'] in wanted]
        if wanted != {m['key'] for m in models}:
            raise ValueError('Unknown model key')
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'width': 64, 'height': 64, 'anti_aliasing': 0})
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, Gf
    import omni.usd
    import omni.physics.tensors as tensors
    from omni.physx import get_physx_simulation_interface
    from isaacsim.core.version import get_version

    report = {
        'probe_version': 'native_basic_v1', 'date': '2026-11-17',
        'registry_sha256': hashlib.sha256(args.registry.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'isaac_sim_version': list(get_version()),
        'scope': 'fixed-base articulation, six selected revolute DOFs, finite native '
                 'limits, joint readback, terminal-link transforms, Jacobians and gravity compensation',
        'remaining_admission': ['named TCP transform', 'payload gravity difference',
            'Jacobian finite-difference agreement', 'full-range collision and floor rejection',
            'compliance equilibrium', '8-counterfactual labels and native replay'],
        'models': [],
    }
    physics = get_physx_simulation_interface()
    root = Path(registry['asset_root'])
    try:
        for model in models:
            result = {'key': model['key'], 'asset_relative_path': model['asset_relative_path'],
                      'status': 'failed', 'poses': args.poses}
            simulation = None
            attached = False
            started = time.time()
            try:
                asset = root / model['asset_relative_path']
                result['asset_sha256'] = hashlib.sha256(asset.read_bytes()).hexdigest()
                arm_names = model.get('arm_joint_names') or []
                if len(arm_names) != 6:
                    raise ValueError('Static six-joint admission has not been established')
                source = Usd.Stage.Open(str(asset))
                joint_by_name = {p.GetName(): UsdPhysics.Joint(p) for p in source.Traverse()
                                 if p.IsA(UsdPhysics.Joint)}
                arm = [joint_by_name[n] for n in arm_names]
                if not all(j.GetPrim().IsA(UsdPhysics.RevoluteJoint) for j in arm):
                    raise ValueError('Selected arm is not six revolute joints')
                terminal = str(arm[-1].GetBody1Rel().GetTargets()[0]).rsplit('/', 1)[-1]
                ctx = omni.usd.get_context()
                ctx.new_stage()
                stage = ctx.get_stage()
                UsdGeom.SetStageMetersPerUnit(stage, 1)
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.Xform.Define(stage, '/World')
                scene = UsdPhysics.Scene.Define(stage, '/World/physicsScene')
                scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
                scene.CreateGravityMagnitudeAttr(9.81)
                stage.DefinePrim('/World/robot', 'Xform').GetReferences().AddReference(str(asset))
                # Only the already documented v4 M900 closure treatment is inherited.
                if model['key'] == 'fanuc_m900ib280':
                    for prim in stage.Traverse():
                        if prim.IsA(UsdPhysics.Joint) and prim.GetName() == 'P2_01':
                            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
                    result['session_overlay'] = 'v4 baseline P2_01 disabled; source USD unchanged'
                articulation_roots = [str(p.GetPath()) for p in stage.Traverse()
                                      if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
                if len(articulation_roots) != 1:
                    raise ValueError(f'Expected one articulation root, found {articulation_roots}')
                stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
                physics.attach_stage(stage_id)
                attached = True
                physics.simulate(1/60, 0)
                physics.fetch_results()
                simulation = tensors.create_simulation_view('numpy', stage_id=stage_id)
                simulation.set_subspace_roots('/')
                view = simulation.create_articulation_view(articulation_roots[0])
                if view.count != 1 or not view.shared_metatype.fixed_base:
                    raise ValueError('One fixed-base articulation is required')
                dofs = list(view.shared_metatype.dof_names)
                links = list(view.shared_metatype.link_names)
                indices = [dofs.index(n) for n in arm_names]
                last = links.index(terminal)
                if last == 0:
                    raise ValueError('Terminal link unexpectedly equals fixed root')
                limits = view.get_dof_limits()[0, indices].astype(float)
                if not np.all(np.isfinite(limits)) or not np.all(limits[:, 1] > limits[:, 0]):
                    raise ValueError('Invalid finite joint ranges')
                if not np.all(limits[:, 1]-limits[:, 0] > np.deg2rad(.2)):
                    raise ValueError('Joint limits narrower than margin')
                qfull = view.get_dof_positions().copy()
                initial = qfull.copy()
                index = np.array([0], dtype=np.uint32)
                rng = np.random.default_rng(20261117)
                low, high = limits[:, 0]+np.deg2rad(.1), limits[:, 1]-np.deg2rad(.1)
                positions, gravity_norms = [], []
                maximum_readback_error = 0.
                for q in rng.uniform(low, high, size=(args.poses, 6)):
                    qfull[0, indices] = q
                    view.set_dof_positions(qfull, index)
                    simulation.update_articulations_kinematic()
                    state = view.get_link_transforms()[0, last].astype(float)
                    jac = view.get_jacobians()[0, last-1][:, indices]
                    gravity = view.get_gravity_compensation_forces()[0, indices]
                    actual = view.get_dof_positions()[0, indices].astype(float)
                    if not all(np.all(np.isfinite(v)) for v in (state, jac, gravity, actual)):
                        raise ValueError('Nonfinite native state, Jacobian or gravity')
                    if abs(np.linalg.norm(state[3:])-1) > 1e-4:
                        raise ValueError('Native transform quaternion is not unit')
                    if np.linalg.norm(jac) < 1e-8:
                        raise ValueError('Degenerate all-zero native Jacobian')
                    maximum_readback_error = max(maximum_readback_error, float(np.max(np.abs(q-actual))))
                    positions.append(state[:3])
                    gravity_norms.append(float(np.linalg.norm(gravity)))
                if maximum_readback_error > 2e-5:
                    raise ValueError(f'Joint readback error {maximum_readback_error}')
                span = float(np.linalg.norm(np.ptp(positions, axis=0)))
                if span < .05:
                    raise ValueError('Insufficient terminal-link motion across probe poses')
                result.update(status='basic_probe_passed', arm_joint_names=arm_names,
                    native_dof_names=dofs, auxiliary_dofs=[n for n in dofs if n not in arm_names],
                    auxiliary_positions_rad={n: float(initial[0, i]) for i, n in enumerate(dofs) if n not in arm_names},
                    terminal_link=terminal, joint_limits_deg=np.rad2deg(limits).tolist(),
                    max_joint_readback_error_rad=maximum_readback_error,
                    terminal_position_span_m=span, native_gravity_norm_nm=gravity_norms)
            except Exception as error:
                result['error'] = f'{type(error).__name__}: {error}'
            finally:
                if simulation is not None:
                    simulation.invalidate()
                if attached:
                    physics.detach_stage()
            result['elapsed_seconds'] = round(time.time()-started, 3)
            report['models'].append(result)
            report['counts'] = {state: sum(m['status'] == state for m in report['models'])
                                for state in ('basic_probe_passed', 'failed')}
            save(args.output, report)
            print('PROBE_RESULT', model['key'], result['status'], result.get('error', ''), flush=True)
    finally:
        app.close(skip_cleanup=True)


if __name__ == '__main__':
    main()
