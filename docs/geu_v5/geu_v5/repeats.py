"""Optional repeated-observation task. The main nested support stays intact."""
from .tasks import nested_order


def repetition_order(groups,rows,seed,repetitions):
    if type(repetitions) is not int or repetitions not in (1,2,3):
        raise ValueError("Repetition strategy must be 1, 2 or 3")
    ordered=nested_order(groups,rows,seed)
    conditions={}
    for row in ordered:
        conditions.setdefault(row[:2],[]).append(row)
    return [row for group in conditions.values() if len(group)==3 for row in group[:repetitions]]

