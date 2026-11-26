"""Exercise numerical summaries and final report with synthetic arrays only, isolated from official data."""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

import kr300
import report_external as report
import summarize as stats
from protocol import SEEDS,BUDGETS,MODES
from score_external import METHODS,atomic
def run():
    source=kr300.HERE
    with tempfile.TemporaryDirectory(prefix="dry_summary_",dir=source) as sandbox:
        box=Path(sandbox)
        rows=[(ws,pose,m) for ws in (1,2) for pose in range(4) for m in (4.,72. if ws==1 else 68.,120.)]
        ws,g,m=np.array(rows).T
        rng=np.random.default_rng(12)
        db={"group":(ws*10+g).astype(int),"ws":ws,"mass":m,"q":np.repeat(np.zeros((8,6)),3,axis=0),
            "nominal":np.zeros((24,3)),"observed":rng.normal(size=(24,3))}
        choice={"candidate":"synthetic-rehearsal","weights_sha256":"not-research"}
        tasks={};gtpn={}
        for w in (1,2):
            for mode in MODES:
                ids=np.flatnonzero((ws==w)&(np.isin(m,[4.,120.]) if mode=="workspace_transfer" else True))
                for n in BUDGETS:
                    for seed in SEEDS:
                        key=f"w{w}_{mode}_n{n}_s{seed}"
                        s=list(range(100,100+n))
                        tasks[key]={"workspace":w,"mode":mode,"budget":n,"seed":seed,"support_ids":s,"query_sha256":kr300.stable(*map(int,ids))}
                        folder=box/"scores"/key;folder.mkdir(parents=True)
                        f=folder/"first.npz";np.savez(f,ids=ids,support=s,pred=np.zeros((len(ids),6)));digest=kr300.sha(f)
                        for method in METHODS:(folder/(method+".npz")).hardlink_to(f)
                        atomic(folder/"finished.json",dict(parent_candidate_total_max_absolute=0,parent_total_bitwise_equal=True,
                              candidate_sha256=choice["weights_sha256"],method_files={k:digest for k in METHODS}))
                        if mode=="local_known" and n==64:
                            fr=box/"gtpn64"/key;fr.mkdir(parents=True)
                            (fr/"pred.npz").hardlink_to(f);gtpn[key]=digest
        atomic(box/"tasks.json",tasks)
        atomic(box/"gtpn64/complete.json",gtpn)
        for fname in ("registration.json","admission.json","frozen_protocol.json"):atomic(box/fname,{})
        atomic(box/"mass_completion.json",dict(candidate_sha256=choice["weights_sha256"],results=[]))
        stats.HERE=report.HERE=box;stats.data=report.data=lambda:db;stats.check_lock=report.check_lock=lambda:choice
        stats.summarize();report.main();record=json.loads((box/"complete.json").read_bytes())
        intervals=list(csv.DictReader((box/"paired_pose_intervals.csv").open()))
        assert len(intervals)==2*5*4*2*len(METHODS)
        assert all(float(r["candidate_minus_reference_mm"])==0 for r in intervals)
        extras=list(csv.DictReader((box/"paired_GTPN64.csv").open()))
        assert len(extras)==4
        assert all(float(r["paired95_high_mm"])==0 for r in extras)
        assert record["n_tasks"]==200 and record["n_common_methods"]==15
        atomic(source/"technical_summary_rehearsal.json",dict(synthetic_only=True,count=200,n_intervals=len(intervals),gtpn_paired_intervals=4,all_shared_contrasts_zero=True))
if __name__=="__main__":
    run()
