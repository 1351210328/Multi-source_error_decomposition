"""Compare public command libraries and hashed installation/seed identities, with no model or test labels."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from audit_data import FRESH, atomic
from dataset import HERE, PROD, digest, read


def summarize(root, key):
    conf = read(root/'scenes'/(key+'.json'))
    with np.load(root/'fast_cache'/(key+'.npz'), allow_pickle=False) as pack:
        fields = pack['fields'].tolist()
        indices = [fields.index(f'joint_angle_ideal_{i}_deg') for i in range(1,7)]
        poses, ix = np.unique(pack['pose'], return_index=True)
        assert len(poses) == conf['unique_poses'] == 200
        commands = pack['values'][ix][:,indices].astype(np.float64)
    fields = ['installation_translation_scene_mm', 'installation_euler_scene_deg', 'joint_offset_deg',
              'joint_compliance_rad_per_nm', 'unknown_field']
    signature = hashlib.sha256(json.dumps([conf[k] for k in fields], sort_keys=True).encode()).hexdigest()
    return dict(key=key, model=conf['robot_model'], seeds=[conf['seed'], conf['noise_seed'],
                conf['repeat_seed'],read(root/'receipts'/(key+'.json'))['plan']['target_seed']], fingerprint=signature,
                fixed_parent=conf['parent_fixed_scene_id'], commands=commands)


def packed(q):
    return [tuple(x) for x in np.round(q*1e5).astype(np.int64)]


def main():
    old = PROD/'strict_v1'
    manifest = old/'freeze_audit_v1/standard4300.jsonl'
    ids = [json.loads(line)['physical_id'] for line in manifest.read_text().splitlines()]
    fresh_ids = [r['parent'] for r in read(HERE/'design.json')['roles'] if r['role']=='blind']
    assert len(set(ids))==4300 and len(set(fresh_ids))==24
    with ThreadPoolExecutor(max_workers=6) as pool:
        legacy = list(pool.map(lambda k:summarize(old,k), ids))
        fresh = list(pool.map(lambda k:summarize(FRESH,k), fresh_ids))
    rows = []
    for model in sorted({r['model'] for r in fresh}):
        ref = np.concatenate([x['commands'] for x in legacy if x['model']==model])
        target = np.concatenate([x['commands'] for x in fresh if x['model']==model])
        distances = cKDTree(ref).query(target,k=1)[0]
        rows.append(dict(model=model, old_commands=len(ref), fresh_commands=len(target),
             rounded_command_matches=len(set(packed(ref)) & set(packed(target))),
             min_nominal_joint_vector_distance_deg=float(distances.min()),
             median_nearest_nominal_joint_vector_distance_deg=float(np.median(distances))))
    record = dict(known_installations=len(ids),new_installations=len(fresh_ids),models=len(rows),
          source_manifest_sha256=digest(manifest),old_all_commanded_poses=sum(len(x['commands']) for x in legacy),
          new_all_commanded_poses=sum(len(x['commands']) for x in fresh),model_wise=rows,
          fixed_parent_overlap=len({x['fixed_parent'] for x in legacy} & {x['fixed_parent'] for x in fresh}),
          physical_id_overlap=len(set(ids) & set(fresh_ids)),
          full_latent_fingerprint_overlap=len({x['fingerprint'] for x in legacy} & {x['fingerprint'] for x in fresh}),
          all_seed_values_overlap=len(set(chain.from_iterable(x['seeds'] for x in legacy)) & set(chain.from_iterable(x['seeds'] for x in fresh))),
          total_rounded_command_matches=sum(x['rounded_command_matches'] for x in rows),
          min_same_model_nominal_joint_vector_distance_deg=min(x['min_nominal_joint_vector_distance_deg'] for x in rows),
          scope='All same-robot numeric joint command vectors in their original degree chart. Six coordinates quantized to 0.00001 degree for count, direct Euclidean distance for nearest-neighbor check. No wrapping, model scores or response labels.')
    assert max(record[k] for k in ('fixed_parent_overlap','physical_id_overlap','full_latent_fingerprint_overlap',
                    'all_seed_values_overlap','total_rounded_command_matches')) == 0
    atomic(HERE/'audit/independent_parent_isolation.json',record)


if __name__=='__main__':
    main()

