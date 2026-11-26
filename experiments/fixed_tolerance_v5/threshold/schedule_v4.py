"""Use v4's registered development visibility and layout, replicate across budgets."""
from collect import schedule

DEVELOPMENT_SEED=21573

def assignments():
    return [(sid,profile,layout,DEVELOPMENT_SEED)
            for role,sid,old_budget,profile,layout in schedule("development")]
