"""Independent model-count and installation-count controls for the training pool."""
from collections import defaultdict, deque
from hashlib import sha256


def select_training_models(entries, names, maximum, seed):
    if maximum is None:return names
    if maximum<1:raise ValueError("The model limit must be positive")
    by_brand=defaultdict(lambda:defaultdict(int))
    for name in names:
        r=entries[name];by_brand[r["brand"]][r["model"]]+=1
    # Start with family-size representatives that can supply many independent installations.
    def rank(x):return sha256(f"{seed}/{x}".encode()).digest()
    pools={b:deque(sorted(ms,key=lambda m:(-ms[m],rank(m)))) for b,ms in by_brand.items()}
    order=deque(sorted(pools,key=rank));models=[]
    while order and len(models)<maximum:
        b=order.popleft();models.append(pools[b].popleft())
        if pools[b]:order.append(b)
    chosen=set(models)
    return [name for name in names if entries[name]["model"] in chosen]
