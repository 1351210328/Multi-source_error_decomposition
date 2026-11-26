"""Record acknowledged model consumption and independently reconcile row roles against the frozen plan."""
import argparse
import collections
from contextlib import ExitStack, closing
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
        values=(m["scene_id"],c["parent_fixed_scene_id"],c["source_csv_sha256"],m["split"],m["output_frame"],
                str(c["seed"]),c["n_support"],c["support_poses"],c["fold"],m["profile"],float(c["missing_rate"]),c["plan_digest"],pack(sr),pack(qr))
        return self._ack(values,event_id)

    def close(self):
        if self.db is not None:
            self.db.execute("UPDATE receipt SET status='closed'");self.db.commit();self.db.close();self.db=None

    def __enter__(self):return self
    def __exit__(self,exc_type,exc,tb):
        if exc_type is None:self.close()
        elif self.db is not None:self.db.close();self.db=None

def audit(directory,split,frames="either",expected_ids=None,allow_open=False):
    """Read committed events without constructing or evaluating a network.

    frames='either' allows declared complete scenes in one or both frames. Both views
    count once toward the original physical denominator. 'both' requires two complete
    per-frame traversals; scene/actual_base require just the named view. expected_ids
    defaults to the entire frozen split; explicit subsets are identified in the output.
    """
    require(split in SPLITS and frames in ("either","both","scene","actual_base"),"Invalid audit scope")
    cohort=set(scene_ids(split));want=cohort if expected_ids is None else set(expected_ids)
    require(bool(want) and want<=cohort,"Requested installation crosses frozen split")
    allmeta=_manifest()
    expected_rows=sum(allmeta[f]["rows"] for f in want)
    ledger_paths=sorted(Path(directory).glob("worker_*.sqlite3"))
    require(bool(ledger_paths),"No actual-consumption ledger shards")
    events=0;overlap_across_frames=0;source_rows=0;support_rows=0
    missing_role_scenes=0;duplicate_query_rows=0;unqueried_support=0;frame_tallies=collections.defaultdict(collections.Counter)
    per_seed=collections.Counter();commits={};aliases=0;details=[]
    with ExitStack() as stack:
        owners=collections.defaultdict(list)
        for path in ledger_paths:
            conn=stack.enter_context(closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=60)))
            conn.execute("BEGIN")
            ident=conn.execute("SELECT schema,manifest,status FROM receipt").fetchone()
            require(ident and ident[:2]==(SCHEMA,MANIFEST_SHA256) and (allow_open or ident[2]=="closed"),"Open or invalid runtime ledger "+str(path))
            for (fid,) in conn.execute("SELECT DISTINCT fid FROM events"):
                require(fid in want,"Runtime consumption outside requested population: "+fid)
                owners[fid].append(conn)
        for fid,dbs in sorted(owners.items()):
            s=open_scene(fid,"scene",split)
            n=s.n_rows;view_q={};union_support=np.zeros(n,dtype=bool);plans={};tasks=collections.defaultdict(dict)
            for db in dbs:
                for row in db.execute("SELECT * FROM events WHERE fid=?",(fid,)):
                    event,_,parent,source,sp,frame,seed,budget,nposes,fold,profile,rate,plan,sr,qr=row
                    # Across pooled shards, a stable optimizer transaction/chunk ID means one physical acknowledgement.
                    identity=_digest(row[1:]);prior=commits.get(event)
                    if prior is not None:
                        require(prior==identity,"A commit ID has conflicting content across workers")
                        aliases+=1;continue
                    commits[event]=identity
                    require((parent,source,sp)==(s.parent,s.raw_sha256,s.split) and frame in ("scene","actual_base") and fold in (0,1),"Ledger provenance mismatch")
                    if frames in ("scene","actual_base"):require(frame==frames,"Unexpected coordinate view")
                    key=(seed,budget,nposes,profile,rate)
                    if key not in plans:plans[key]=s.episodes(budget,int(seed),profile,rate,support_poses=nposes)
                    ep=plans[key][fold];sup=unpack(sr);query=unpack(qr)
                    require(plan==ep.plan_digest and np.array_equal(sup,ep.support_rows),"Replayed support or role plan differs")
                    ep._check(query)
                    require(not set(s.group_by_row[sup])&set(s.group_by_row[query]),"Support/query pose leakage")
                    cached=tasks[(frame,key)]
                    if fold not in cached:
                        cached[fold]=np.zeros(n,dtype=np.uint32)
                    cached[fold][query]+=1
                    union_support[sup]=True;events+=1;per_seed[(frame,seed,budget,profile)]+=1
                    frame_tallies[frame]["support_exposures"]+=len(sup)
                    frame_tallies[frame]["query_exposures"]+=len(query)
            for (frame,key),folds in tasks.items():
                valid=True;twocount=np.zeros(n,dtype=np.uint32)
                for fold,ep in enumerate(plans[key]):
                    counted=folds.get(fold,np.zeros(n,dtype=np.uint32))
                    other=folds.get(1-fold,np.zeros(n,dtype=np.uint32))
                    twocount+=counted
                    if not np.all(counted[ep.query_rows]==1):valid=False
                    unqueried_support+=int(np.sum(other[ep.support_rows]==0))
                duplicate_query_rows+=int(np.maximum(twocount.astype(np.int64)-1,0).sum())
                if not valid:missing_role_scenes+=1
                view_q.setdefault(frame,np.zeros(n,dtype=bool))[:]|=twocount>0
            if frames=="both" and set(view_q)!={"scene","actual_base"}:missing_role_scenes+=1
            masks=list(view_q.values());union=np.logical_or.reduce(masks) if masks else np.zeros(n,dtype=bool)
            both=int(np.logical_and.reduce(masks).sum()) if len(masks)==2 else 0
            overlap_across_frames+=both;source_rows+=int(union.sum());support_rows+=int(union_support.sum())
            for frame,m in view_q.items():
                frame_tallies[frame]["installations"]+=1
                frame_tallies[frame]["distinct_frame_rows"]+=int(m.sum())
            details.append((fid,int(union.sum()),n,both))
    observed={x[0] for x in details}
    ok=(len(observed)==len(want) and source_rows==expected_rows and missing_role_scenes==0 and
        duplicate_query_rows==0 and unqueried_support==0)
    return dict(schema=SCHEMA,passed=ok,frozen_manifest_sha256=MANIFEST_SHA256,split=split,frame_requirement=frames,
                cohort="entire_frozen_split" if want==cohort else "explicit_subset",expected_installations=len(want),
                observed_installations=len(observed),expected_physical_rows=expected_rows,distinct_physical_query_rows=source_rows,
                distinct_support_rows=support_rows,missing_physical_rows=expected_rows-source_rows,
                physical_query_rows_seen_in_both_frames=overlap_across_frames,per_frame=dict(frame_tallies),
                incomplete_frame_plan_count=missing_role_scenes,excess_query_exposures_within_plan=duplicate_query_rows,
                planned_support_records_without_opposite_query=unqueried_support,committed_chunks=events,
                identical_ack_retries_across_shards=aliases,observed_schedule_count=len(per_seed),
                row_coverage_receipt_sha256=hashlib.sha256(json.dumps(details,separators=(",",":")).encode()).hexdigest(),
                missing_installation_ids=sorted(want-observed))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path);p.add_argument("--split",choices=SPLITS,required=True)
    p.add_argument("--frames",choices=["scene","actual_base","both","either"],default="either")
    p.add_argument("--output",type=Path);p.add_argument("--allow-open",action="store_true")
    args=p.parse_args();result=audit(args.directory,args.split,args.frames,allow_open=args.allow_open)
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output:
        tmp=args.output.with_suffix(".tmp");tmp.write_text(text);os.replace(tmp,args.output)
    print(text,flush=True)
    sys.exit(0 if result["passed"] else 2)
