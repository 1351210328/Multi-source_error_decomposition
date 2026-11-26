"""Generate a pose-region evaluation using only commanded TCP workspace locations."""
import random
import numpy as np


def regional_task(scene, n_support, n_query, seed, profile, missing_rate=.5, episode=0,
                  train_inside=False):
    """The top quartile of commanded robot-base Z is held out from this support set."""
    from task_frame_adapter import adapt_task
    cfg, _, rows, by_pose, _ = scene.raw
    from scipy.spatial.transform import Rotation
    q=cfg["nominal_base_quaternion_wxyz"]
    rot=Rotation.from_quat(q,scalar_first=True).as_matrix()
    center=np.array(cfg["nominal_base_position_scene_mm"])
    z=[]
    for group in scene.groups:
        points=[]
        for pose in group:
            i=next(iter(by_pose[pose].values()))[0]
            row=rows[i]
            p=np.array([float(row["tcp_position_ideal_"+k+"_mm"]) for k in "xyz"])
            points.append(((p-center) @ rot)[2])
        z.append(np.mean(points))
    indices=np.argsort(z,kind="stable").tolist()
    cut=3*len(indices)//4
    low,high=indices[:cut],indices[cut:]
    rng=random.Random(scene.official.stable_seed("region-z-quarter",seed,scene.scene,episode,n_support,n_query))
    rng.shuffle(low);rng.shuffle(high)
    if n_support+n_query>len(low) and train_inside:raise ValueError("Insufficient interior groups")
    if n_support>len(low) or n_query>len(high):raise ValueError("Insufficient disjoint groups")
    src=low[:n_support]
    dest=low[n_support:n_support+n_query] if train_inside else high[:n_query]
    # Official sampler shuffles the group list. Invert that permutation so its output follows
    # the predeclared spatial partitions while retaining its own mass, repeat and mask rules.
    sample_seed=scene.official.stable_seed(seed,scene.scene,n_support,n_query,episode,None)
    order=list(range(len(scene.groups)));random.Random(sample_seed).shuffle(order)
    chosen=src+dest; selected=set(chosen);other=[i for i in range(len(order)) if i not in selected]
    groups=[None]*len(order)
    for slot,idx in zip(order,chosen+other):groups[slot]=scene.groups[idx]
    task=scene.official.make_task(scene.raw,groups,scene.split,seed,n_support,n_query,episode,profile,missing_rate)
    task=adapt_task(task,scene.frame,root=scene.root)
    task["metadata"]["workspace_region"]={"dimension":"nominal-base TCP z","upper_quartile_start_mm":z[indices[cut]],
        "stage":"training_lower_75_percent" if train_inside else "support_lower_75_query_upper_25_percent"}
    return task
