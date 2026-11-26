import numpy as np
def paired_bootstrap(candidate, reference, group_ids):
    """Same 10,000 paired support/pose resamples and seed as the first frozen real study."""
    groups,inverse=np.unique(group_ids,return_inverse=True)
    count=np.bincount(inverse);g=len(groups);rng=np.random.default_rng(79191)
    selected=rng.integers(len(candidate),size=(10000,len(candidate)))
    pose_count=rng.multinomial(g,np.ones(g)/g,size=10000)
    def draw(errors):
        a=np.stack([np.bincount(inverse,weights=np.abs(e).mean(1)) for e in errors])
        return np.einsum('bg,bg->b',a[selected].mean(1),pose_count)/(pose_count@count)
    ca,co=draw(candidate),draw(reference)
    ratio=ca/co
    return {'candidate_macro_mae_mm':float(np.mean(np.abs(candidate))),
            'reference_macro_mae_mm':float(np.mean(np.abs(reference))),
            'ratio':float(np.mean(np.abs(candidate))/np.mean(np.abs(reference))),
            'ratio_upper95':float(np.quantile(ratio,.95)),
            'difference_ci95_mm':np.quantile(ca-co,[.025,.975]).tolist(),
            'candidate_ci95_mm':np.quantile(ca,[.025,.975]).tolist(),
            'n_query_records':len(inverse),'n_pose_groups':g,'n_support_draws':len(candidate)}
