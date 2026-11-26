"""Produce fixed-study aggregate tables only after the expected seed panels exist."""
from pathlib import Path
import subprocess,time,sys,json
import fcntl
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
jobs=[(g,m,seed) for g,seed in [('strict_growth_1200',[17,29,41]),('strict_growth_2500',[17,41]),('strict_standard',[17,29,41,53,67])] for m in (['v012'] if g=='strict_growth_1200' else ['v012','v009'])]
with (HERE/'aggregator.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    todo=list(jobs)
    while todo:
        for g,m,seeds in todo[:]:
            path=HERE/'runs'/f'{g}_{m}_real_aggregate'
            if (path/'summary.json').exists():todo.remove((g,m,seeds));continue
            ready=all((ROOT/'evaluation/v003/runs'/f'{g}_{m}_s{s}_dev'/'summary.json').exists() for s in seeds)
            if ready:
                args=[ROOT/'scripts/network_python',HERE/'summarize_growth.py','--stage',g,'--model',m,'--seeds',*seeds,'--output',path]
                subprocess.run(list(map(str,args)),check=True,cwd=ROOT);todo.remove((g,m,seeds));print('aggregated',g,m,flush=True)
        if todo:time.sleep(25)
