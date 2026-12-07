"""Persistent phase-one dispatcher. Linux flock leases survive dispatcher death."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from .scheduler_resources import allocate


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    tmp = p.with_name("."+p.name+"."+uuid4().hex)
    with tmp.open("x") as stream:
        json.dump(obj,stream,ensure_ascii=False,allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,p)
    fd = os.open(p.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def lock(path, *, block=True):
    with path.open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
        yield stream


def leased(path):
    try:
        with lock(path,block=False):
            return False
    except BlockingIOError:
        return True


def proc(pid):
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
    return dict(pid=pid,start_ticks=int(stat[19]),boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def alive(identity):
    try:
        return proc(identity["pid"])==identity
    except (OSError,TypeError,KeyError):
        return False


def line(path, obj):
    with path.open("a") as stream:
        stream.write(json.dumps(dict(time=time.time(),**obj))+"\n")


class Dispatcher:
    def __init__(self, backend):
        self.b=backend
        self.root=backend.control
        self.state=self.root/"orchestrator_state.json"
        self.stopfile=self.root/"stop.json"

    def initial(self):
        return dict(identity=self.b.identity,daemon=None,status="INITIALIZING",tasks={
            m:dict(state="PENDING",attempt=None) for m in "BEG"},final=None)

    def load(self):
        state=read(self.state)
        if state["identity"]!=self.b.identity:
            raise ValueError("Run/release identity changed")
        return state

    def start(self, resume=False, retry_failed=False):
        self.b.approved()
        self.root.mkdir(exist_ok=True,parents=True)
        with lock(self.root/"control.lock"):
            if self.state.exists():
                st=self.load()
                if leased(self.root/"daemon.lock") and alive(st["daemon"]):
                    return st
                if not resume:
                    raise ValueError("Existing run; inspect status and use resume")
                if st["status"]=="FINISHED":
                    return st
                if self.stopfile.exists():
                    self.stopfile.rename(self.root/("stop_"+uuid4().hex+".json"))
                for t in st["tasks"].values():
                    if t["state"]=="CANCELLED" or (retry_failed and t["state"]=="FAILED"):
                        t.update(state="PENDING",attempt=None)
            else:
                if resume or self.b.output.exists():
                    raise ValueError("Missing scheduler identity or conflicting output")
                st=self.initial()
            with lock(self.root/"daemon.lock",block=False) as lease:
                logfile=self.root/"dispatcher.log"
                with logfile.open("ab") as log:
                    p=subprocess.Popen(self.b.cli+["_daemon",str(lease.fileno())],
                        pass_fds=(lease.fileno(),),start_new_session=True,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT)
                st.update(daemon=proc(p.pid),status="STARTING")
                save(self.state,st)
        for _ in range(300):
            st=self.load()
            if not alive(st["daemon"]) or p.poll() is not None:
                if st["status"]=="FINISHED":
                    return st
                raise RuntimeError("Dispatcher exited during handshake: "+str(logfile))
            if st["status"]=="ACTIVE" and st["daemon"]["pid"]==p.pid and leased(self.root/"daemon.lock"):
                return st
            time.sleep(.1)
        raise RuntimeError("Dispatcher handshake timed out; inspect status before resume")

    def stop(self):
        with lock(self.root/"control.lock"):
            st=self.load()
            if st["status"]=="FINISHED":
                return st
            save(self.stopfile,dict(time=time.time(),action="stop_dispatch"))
            for t in st["tasks"].values():
                if t["state"] in ("PENDING","WAITING_FOR_GPU","WAITING_FOR_DEPENDENCY"):
                    t["state"]="CANCELLED"
            st["status"]="PAUSED"
            save(self.state,st)
        return st

    def start_job(self, st, m, gpu):
        t=st["tasks"][m]
        attempt=uuid4().hex
        d=self.root/m/attempt
        d.mkdir(parents=True)
        with lock(self.root/(m+".lease"),block=False) as lease:
            t.update(state="RUNNING",gpu=gpu,attempt=attempt,reason=None,started=time.time())
            save(self.state,st)  # Write intent before fork; lock spans exec via pass_fds.
            with (d/"worker.log").open("xb") as log:
                p=subprocess.Popen(self.b.cli+["_worker",m,attempt,str(lease.fileno())],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),pass_fds=(lease.fileno(),),
                    start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            t["worker"]=proc(p.pid)
            save(self.state,st)
            line(self.root/"events.jsonl",dict(event="launch",model=m,attempt=attempt,gpu=gpu))

    def worker(self,m,attempt,fd):
        # No training command is accepted from state, environment or caller.
        if os.fstat(fd).st_ino!=(self.root/(m+".lease")).stat().st_ino:
            raise PermissionError("Foreign worker lease")
        st=self.load()
        t=st["tasks"][m]
        if (t["state"],t["attempt"],t["gpu"])!=("RUNNING",attempt,os.environ["CUDA_VISIBLE_DEVICES"]):
            raise PermissionError("Foreign worker attempt")
        d=self.root/m/attempt
        try:
            self.b.approved()
            self.b.dependency(m)
            if not self.b.slot_ok(m):
                result=dict(state="WAITING_FOR_GPU",reason="Resources changed before exec")
                save(d/"exit.json",dict(**result,finished=time.time()))
                return result
            with (d/"training.log").open("xb") as log, (d/"error.log").open("xb") as err:
                p=subprocess.Popen(self.b.command(m),stdin=subprocess.DEVNULL,stdout=log,stderr=err,
                                   pass_fds=(fd,),env=self.b.env())
                save(d/"training_pid.json",proc(p.pid))
                rc=p.wait()
            if rc:
                raise RuntimeError(f"Training exited {rc}; see {d}/error.log")
            seal=self.b.completed(m)
            result=dict(state="COMPLETED",receipt=seal)
        except Exception as exc:
            result=dict(state="FAILED",reason=repr(exc))
        save(d/"exit.json",dict(**result,finished=time.time()))
        return result

    def reconcile(self,st,recovery):
        for m,t in st["tasks"].items():
            if t["state"]!="RUNNING":
                continue
            d=self.root/m/t["attempt"]
            if (d/"training_pid.json").exists():
                t["trainer"]=read(d/"training_pid.json")
            if leased(self.root/(m+".lease")):
                continue
            if (d/"exit.json").exists():
                t.update(read(d/"exit.json"))
            elif self.b.has_completion(m):
                try:
                    t.update(state="COMPLETED",receipt=self.b.completed(m))
                except Exception as exc:
                    t.update(state="FAILED",reason=f"Invalid recovered completion: {exc!r}")
            elif recovery:
                t.update(state="PENDING",reason="Interrupted attempt; replay committed epoch events")
            else:
                t.update(state="FAILED",reason="Worker disappeared without a completion receipt")
            line(self.root/"events.jsonl",dict(event=t["state"],model=m,attempt=t["attempt"]))

    def tick(self,st,hw):
        live=[]
        for m in "BEG":
            t=st["tasks"][m]
            if t["state"] in ("COMPLETED","RUNNING","FAILED","CANCELLED"):
                continue
            if m=="G" and st["tasks"]["B"]["state"]!="COMPLETED":
                t["state"]=("CANCELLED" if st["tasks"]["B"]["state"] in ("FAILED","CANCELLED")
                            else "WAITING_FOR_DEPENDENCY")
                t["reason"]="Requires successful frozen B-17"
                continue
            t["state"]="WAITING_FOR_GPU"
            live.append(m)
        for m,gpu in allocate(st["tasks"],live,hw,self.b.rules):
            try:
                self.b.dependency(m)
                self.start_job(st,m,gpu)
            except Exception as exc:
                if leased(self.root/(m+".lease")):
                    raise
                st["tasks"][m].update(state="FAILED",reason=repr(exc))

    def daemon(self,fd):
        if os.fstat(fd).st_ino!=(self.root/"daemon.lock").stat().st_ino:
            raise PermissionError("Foreign daemon lease")
        with lock(self.root/"control.lock"):
            st=self.load()
            if st["daemon"]!=proc(os.getpid()):
                raise PermissionError("Foreign daemon PID")
            self.reconcile(st,True)
            st["status"]="ACTIVE"
            save(self.state,st)
        while True:
            with lock(self.root/"control.lock"):
                st=self.load()
                self.reconcile(st,False)
                if self.stopfile.exists():
                    st["status"]="PAUSED"
                    save(self.state,st)
                    return
                try:
                    hw=self.b.resources()
                except (OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
                    hw=dict(error=repr(exc),gpus=[],cpu_idle=0,cpu_total=0,ram_gib=0,disk_gib=0)
                st["resources"]=hw
                for m,t in st["tasks"].items():
                    if t["state"]=="RUNNING":
                        line(self.root/m/t["attempt"]/"resources.jsonl",dict(snapshot=hw))
                self.tick(st,hw)
                states={t["state"] for t in st["tasks"].values()}
                if states=={"COMPLETED"}:
                    # Backend publishes the complete comparison directory atomically.
                    try:
                        st["final"]=self.b.finalize()
                        st["status"]="FINISHED"
                    except Exception as exc:
                        st.update(status="FAILED",final=dict(error=repr(exc)))
                elif states <= {"COMPLETED","FAILED","CANCELLED"}:
                    st["status"]="FAILED"
                st["updated"]=time.time()
                save(self.state,st)
                if st["status"]!="ACTIVE":
                    return
            time.sleep(self.b.rules["poll_seconds"])

    def status(self):
        st=self.load() if self.state.exists() else self.initial()
        if self.state.exists():
            # Read-only observation also exposes results from detached, draining jobs.
            for m,t in st["tasks"].items():
                if t["state"]=="RUNNING":
                    d=self.root/m/t["attempt"]
                    if (d/"training_pid.json").exists():
                        t["trainer"]=read(d/"training_pid.json")
                    if (d/"exit.json").exists():
                        t.update(read(d/"exit.json"))
        return dict(st,daemon_alive=alive(st["daemon"]),resources=self.b.resources())
