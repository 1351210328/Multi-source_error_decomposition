"""Record acknowledged model consumption and independently reconcile row roles against the frozen plan."""
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from contextlib import ExitStack, closing
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import uuid

import numpy as np
try:
    from .full_coverage import MANIFEST_SHA256, SPLITS, _as_rows, _manifest, open_scene, require, scene_ids
except ImportError:
    from full_coverage import MANIFEST_SHA256, SPLITS, _as_rows, _manifest, open_scene, require, scene_ids

try:
    from .row_index import read_index
except ImportError:
    from row_index import read_index

SCHEMA="full_coverage_actual_ack_v2"
COLS=("event","fid","parent","source","split","frame","seed","budget","poses","fold","profile","rate","plan","support","queries")
DDL="""CREATE TABLE IF NOT EXISTS events (
 event TEXT PRIMARY KEY, fid TEXT NOT NULL, parent TEXT NOT NULL, source TEXT NOT NULL, split TEXT NOT NULL,
 frame TEXT NOT NULL, seed TEXT NOT NULL, budget INTEGER NOT NULL, poses INTEGER NOT NULL,
 fold INTEGER NOT NULL, profile TEXT NOT NULL, rate REAL NOT NULL, plan TEXT NOT NULL,
 support BLOB NOT NULL, queries BLOB NOT NULL)"""

def pack(rows):
    v=_as_rows(rows)
    require(len(v)>0 and v.min()>=0 and v.max()<=65535,"Row ID does not fit frozen compact ledger")
    return np.asarray(v,dtype="<u2").tobytes()

def unpack(blob):
    return np.frombuffer(blob,dtype="<u2").astype(np.int32)

def _digest(parts):
    h=hashlib.sha256()
    for p in parts:
        b=p if isinstance(p,bytes) else str(p).encode()
        h.update(len(b).to_bytes(8,"little"));h.update(b)
    return h.hexdigest()

@lru_cache(maxsize=8)
def _materialized_episode(fid,frame,split,seed,budget,poses,profile,rate,fold):
    scene=open_scene(fid,frame,expected_split=split)
    require(fold in (0,1),"Invalid materialized task fold")
    return scene.episodes(budget,int(seed),profile,rate,support_poses=poses)[fold]

class CoverageRecorder:
    """One SQLite shard per writer. Call only after a successful model step/evaluation.

    Use a fresh directory per split/pass or intentionally repeated schedule. Pass a
    stable event_id for a retried acknowledgement. Duplicate/replayed real consumption
    is retained when a distinct event is provided. Distinct processes take distinct
    worker names. For training, an event is an optimizer commit plus its chunk index.
    """
    def __init__(self,directory,worker=None):
        token=str(worker if worker is not None else os.getpid())
        require(bool(re.fullmatch(r"[A-Za-z0-9_.-]+",token)),"Invalid ledger worker name")
        d=Path(directory);d.mkdir(parents=True,exist_ok=True)
        self.path=d/("worker_"+token+".sqlite3")
        self.db=sqlite3.connect(str(self.path),timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute(DDL)
        self.db.execute("CREATE INDEX IF NOT EXISTS events_fid ON events(fid)")
        self.db.execute("CREATE TABLE IF NOT EXISTS receipt(schema TEXT PRIMARY KEY, manifest TEXT NOT NULL, status TEXT NOT NULL)")
        row=self.db.execute("SELECT schema,manifest FROM receipt").fetchone()
        require(row is None or row==(SCHEMA,MANIFEST_SHA256),"Incompatible ledger identity")
        self.db.execute("INSERT OR REPLACE INTO receipt VALUES(?,?,?)",(SCHEMA,MANIFEST_SHA256,"open"));self.db.commit()

    def _ack(self,values,event_id):
        event=str(event_id) if event_id is not None else uuid.uuid4().hex
        require(bool(event),"A commit ID cannot be empty")
        item=(event,*values)
        with self.db:
            existing=self.db.execute("SELECT * FROM events WHERE event=?",(event,)).fetchone()
            if existing is not None:
                require(existing==item,"Cannot reuse a commit ID for different consumed rows")
                return False
            self.db.execute("INSERT INTO events VALUES("+",".join("?" for _ in item)+")",item)
        return True

    def record(self,episode,query_rows,event_id=None):
        """Acknowledge precisely the rows used by the numeric or model-dictionary fast path."""
        s=episode.scene;q=episode._check(query_rows)
        values=(s.physical_id,s.parent,s.raw_sha256,s.split,s.frame,str(episode.seed),episode.n_support,
                episode.support_poses,episode.fold,episode.profile,float(episode.missing_rate),episode.plan_digest,
                pack(episode.support_rows),pack(q))
        return self._ack(values,event_id)

    def record_task(self,task,event_id=None):
        """Convenience for process-pool workers returning materialized task dictionaries."""
        m=task["metadata"];c=m["coverage"];maps=m["records"]
        sr=[v["source_row_0based"] for v in maps["support"]];qr=[v["source_row_0based"] for v in maps["query"]]
        require(len(sr)==len(task["inputs"]["support"])==c["n_support"] and
                len(qr)==len(task["inputs"]["query"])==len(task["targets"]["query"]),"Recorded input/target counts differ")
        ep=_materialized_episode(m["scene_id"],m["output_frame"],m["split"],c["seed"],
                                 c["n_support"],c["support_poses"],m["profile"],c["missing_rate"],c["fold"])
        require(np.array_equal(sr,ep.support_rows) and ep.plan_digest==c["plan_digest"] and
                ep.scene.parent==c["parent_fixed_scene_id"] and ep.scene.raw_sha256==c["source_csv_sha256"] and
                c["scene_rows"]==ep.scene.n_rows,"Materialized task has incorrect support or source identity")
        canonical=ep.task(qr)
        require(canonical["inputs"]==task["inputs"] and canonical["targets"]==task["targets"] and
                canonical["metadata"]["records"]==maps,"Model/label payload differs from its asserted original rows")
        return self.record(ep,qr,event_id)

    def close(self):
        if self.db is not None:
            self.db.execute("UPDATE receipt SET status='closed'");self.db.commit();self.db.close();self.db=None

    def __enter__(self):return self
    def __exit__(self,exc_type,exc,tb):
        if exc_type is None:self.close()
        elif self.db is not None:self.db.close();self.db=None

def _open_db(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True,timeout=60)


def _one_scene(fid, dbs, frames):
    scene=read_index(fid)
    n=scene.n_rows
    tasks={}
    plans={}
    seen_events={}
    support=np.zeros(n,dtype=bool)
    received={}
    counts=collections.Counter()
    views=collections.defaultdict(collections.Counter)
    for db in dbs:
        for row in db.execute("SELECT * FROM events WHERE fid=? ORDER BY event",(fid,)):
            event,_,parent,raw,split,frame,seed,budget,poses,fold,profile,rate,plan,sr,qr=row
            identity=_digest(row[1:])
            if event in seen_events:
                require(seen_events[event]==identity,"Cross-worker event ID collides with different consumed rows")
                counts["identical_ack_retries_across_shards"]+=1
                continue
            seen_events[event]=identity
            require((parent,raw,split)==(scene.parent,scene.raw_sha256,scene.split) and
                    frame in ("scene","actual_base") and fold in (0,1),"Recorded original identity, frame or split mismatch")
            if frames in ("scene","actual_base"):
                require(frame==frames,"A consumed frame is outside the requested audit")
            key=(seed,budget,poses,profile,rate)
            if key not in plans:
                plans[key]=scene.episodes(budget,int(seed),profile,rate,support_poses=poses)
            ep=plans[key][fold]
            s=unpack(sr)
            q=unpack(qr)
            require(ep.plan_digest==plan and np.array_equal(ep.support_rows,s),"Consumed support/role partition differs from the deterministic plan")
            ep._check(q)
            require(not np.isin(scene.group_by_row[q],scene.group_by_row[s]).any(),"Consumed rows cross the support/query posture boundary")
            fold_counts=tasks.setdefault((frame,key),{})
            if fold not in fold_counts:
                fold_counts[fold]=np.zeros(n,dtype=np.uint32)
            fold_counts[fold][q]+=1
            support[s]=True
            views[frame]["support_exposures"]+=len(s)
            views[frame]["query_exposures"]+=len(q)
            counts["committed_chunks"]+=1
    for (frame,key),folds in tasks.items():
        exposure=np.zeros(n,dtype=np.uint32)
        complete=True
        for fold,ep in enumerate(plans[key]):
            actual=folds.get(fold,np.zeros(n,dtype=np.uint32))
            other=folds.get(1-fold,np.zeros(n,dtype=np.uint32))
            complete=complete and np.all(actual[ep.query_rows]==1)
            counts["planned_support_records_without_opposite_query"]+=int((other[ep.support_rows]==0).sum())
            exposure+=actual
        counts["incomplete_frame_plan_count"]+=int(not complete)
        counts["excess_query_exposures_within_plan"]+=int(np.maximum(exposure.astype(np.int64)-1,0).sum())
        if frame not in received:
            received[frame]=np.zeros(n,dtype=np.uint64)
        received[frame]+=exposure
    counts["excess_schedules_in_one_scene_frame"]+=len(tasks)-len(received)
    counts["frame_role_plan_mismatch"]+=int(len(received)==2 and len({key[:3] for frame,key in tasks})>1)
    counts["incomplete_frame_plan_count"]+=int(frames=="both" and set(received)!={"scene","actual_base"})
    for frame,exposure in received.items():
        views[frame]["installations"]+=1
        views[frame]["distinct_frame_rows"]+=int((exposure>0).sum())
        views[frame]["excess_rows_over_one_pass"]+=int(np.maximum(exposure.astype(np.int64)-1,0).sum())
    masks=[v>0 for v in received.values()]
    counts["physical_query_rows_seen_in_both_frames"]+=int(np.logical_and.reduce(masks).sum()) if len(masks)==2 else 0
    counts["distinct_physical_query_rows"]+=int(np.logical_or.reduce(masks).sum()) if masks else 0
    counts["distinct_support_rows"]+=int(support.sum())
    event_hash=_digest([f"{event}:{seen_events[event]}" for event in sorted(seen_events)])
    return fid, dict(counts), dict(views), sorted(set((f,k[0],k[1],k[3]) for f,k in tasks)), event_hash


def _slice(payload):
    bucket,frames,open_allowed=payload
    with ExitStack() as stack:
        dbs={}
        for path in sorted({p for fid,paths in bucket for p in paths}):
            db=stack.enter_context(closing(_open_db(path)))
            db.execute("BEGIN")
            _check_status(db,open_allowed)
            dbs[path]=db
        return [_one_scene(fid,[dbs[path] for path in paths],frames) for fid,paths in bucket]


def _check_status(db,allow_open):
    row=db.execute("SELECT schema,manifest,status FROM receipt").fetchone()
    require(row and row[:2]==(SCHEMA,MANIFEST_SHA256) and (allow_open or row[2]=="closed"),"Receipt scope or writer status invalid")


def audit(directory,split,frames="either",expected_ids=None,allow_open=False,workers=1):
    """Reconcile actual committed model chunks with the frozen source. One directory is one pass.

    A closed ledger set may be sharded over multiple processes. Parallel workers decode
    only structural verified indices, never query targets. Live diagnostics use one
    read snapshot per writer. A final certificate always requires closed ledgers.
    """
    require(split in SPLITS and frames in ("either","both","scene","actual_base"),"Invalid audit scope")
    require(isinstance(workers,int) and 1<=workers<=64,"Workers must be an integer between 1 and 64")
    require(not allow_open or workers==1,"Open-writer diagnostics require one in-process snapshot")
    cohort=set(scene_ids(split))
    want=cohort if expected_ids is None else set(expected_ids)
    require(bool(want) and want<=cohort,"Requested installation crosses frozen split")
    population=_manifest()
    expected_rows=sum(population[f]["rows"] for f in want)
    paths=sorted(str(path.resolve()) for path in Path(directory).glob("worker_*.sqlite3"))
    require(bool(paths),"No actual-consumption ledger shards")
    owners=collections.defaultdict(list)
    event_owners={}
    record_hash=[]
    outcomes=[]
    with ExitStack() as stack:
        dbs={}
        versions={}
        for path in paths:
            db=stack.enter_context(closing(_open_db(path)))
            dbs[path]=db
            versions[path]=db.execute("PRAGMA data_version").fetchone()[0]
            db.execute("BEGIN")
            _check_status(db,allow_open)
            for event,fid in db.execute("SELECT event,fid FROM events"):
                require(fid in want,"Consumed installation outside requested population: "+fid)
                old=event_owners.setdefault(event,fid)
                require(old==fid,"A commit ID is shared by different installations")
            for (fid,) in db.execute("SELECT DISTINCT fid FROM events"):
                owners[fid].append(path)
        ordered=sorted(owners.items())
        if workers==1:
            outcomes=[_one_scene(fid,[dbs[path] for path in names],frames) for fid,names in ordered]
        elif ordered:
            size=min(workers,len(ordered))
            subsets=[(ordered[i::size],frames,False) for i in range(size)]
            # Spawn avoids inheriting live SQLite handles or trainer thread pools.
            with ProcessPoolExecutor(max_workers=size,mp_context=multiprocessing.get_context("spawn")) as pool:
                for part in pool.map(_slice,subsets):
                    outcomes.extend(part)
        if not allow_open:
            for path,db in dbs.items():
                db.rollback()
                require(db.execute("PRAGMA data_version").fetchone()[0]==versions[path],"Writer changed during final audit")
                _check_status(db,False)
            require(paths==sorted(str(p.resolve()) for p in Path(directory).glob("worker_*.sqlite3")),"New worker appeared during final audit")
    counts=collections.Counter()
    per_frame=collections.defaultdict(collections.Counter)
    schedules=set()
    for fid,delta,views,seen,dg in sorted(outcomes):
        counts.update(delta)
        for f,stats in views.items():
            per_frame[f].update(stats)
        schedules.update(map(tuple,seen))
        record_hash.append(fid+":"+dg)
    counts["missing_physical_rows"]=expected_rows-counts["distinct_physical_query_rows"]
    excluded=("incomplete_frame_plan_count","excess_query_exposures_within_plan","planned_support_records_without_opposite_query",
              "excess_schedules_in_one_scene_frame","frame_role_plan_mismatch","missing_physical_rows")
    passed=(len(owners)==len(want) and all(counts[k]==0 for k in excluded))
    for key in (*excluded,"physical_query_rows_seen_in_both_frames","identical_ack_retries_across_shards",
                "distinct_physical_query_rows","distinct_support_rows","committed_chunks"):
        counts.setdefault(key,0)
    return dict(schema=SCHEMA,passed=passed,candidate_final_receipt=passed and not allow_open,live_diagnostic=allow_open,
                frozen_manifest_sha256=MANIFEST_SHA256,split=split,frame_requirement=frames,workers=workers,
                cohort="entire_frozen_split" if want==cohort else "explicit_subset",expected_installations=len(want),
                observed_installations=len(owners),expected_physical_rows=expected_rows,per_frame=dict(per_frame),
                observed_schedule_count=len(schedules),row_coverage_receipt_sha256=_digest(record_hash),
                missing_installation_ids=sorted(want-set(owners)),**counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--split",choices=SPLITS,required=True)
    p.add_argument("--frames",choices=["scene","actual_base","both","either"],default="either")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--ids-file",type=Path,help="Explicit subset, one frozen physical ID per nonempty line")
    p.add_argument("--output",type=Path)
    p.add_argument("--allow-open",action="store_true")
    args=p.parse_args()
    ids=args.ids_file.read_text().split() if args.ids_file else None
    result=audit(args.directory,args.split,args.frames,ids,args.allow_open,args.workers)
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        tmp=args.output.with_name(args.output.name+f".{os.getpid()}.tmp")
        tmp.write_text(text)
        os.replace(tmp,args.output)
    print(text,flush=True)
    return 0 if result["passed"] else 2

if __name__=="__main__":
    sys.exit(main())
