"""Conservatively admit and drain native Isaac workers on this shared server."""
import json
import math
import os
from collections import deque
from pathlib import Path
import signal
import subprocess
import time
import psutil

H=Path(__file__).resolve().parent
LOG=H/'logs'
CONTROL=H/'control'
SHARDS=24
GIB=2**30
POLL=12
RESERVE=max(24.,psutil.virtual_memory().total/GIB*.08)
HOST_CORES=psutil.cpu_count() or 1
EVENTS=LOG/'resource_events.jsonl'
def event(kind,**fields):
    row=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),kind=kind,**fields)
    with EVENTS.open('a') as log:log.write(json.dumps(row)+'\n')
    if kind!='heartbeat':print(json.dumps(row),flush=True)

def gpu_free():
    try:
        cmd=['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits']
        lines=subprocess.check_output(cmd,text=True,timeout=8).splitlines()
        return {i:(mb/1024,util) for i,mb,util in (map(int,line.split(',')) for line in lines) if i<4}
    except (OSError,subprocess.SubprocessError,ValueError):
        return {}

def pressure(name):
    try:
        full=next(line for line in Path('/proc/pressure',name).read_text().splitlines() if line.startswith('full '))
        return float(dict(item.split('=') for item in full.split()[1:])['avg60'])
    except (OSError,StopIteration,KeyError):return 0.

def tree_memory(pid):
    try:
        root=psutil.Process(pid)
        members=[root]+root.children(recursive=True)
    except psutil.Error:return 0.
    total=0
    for item in members:
        try:total+=item.memory_info().rss
        except psutil.Error:pass
    return total/GIB

def retire(slot,why):
    (CONTROL/f'retire_{slot}').touch()
    event('drain_after_current_scene',slot=slot,reason=why)

def stop_process(proc):
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:pass

def main():
    CONTROL.mkdir(exist_ok=True);LOG.mkdir(exist_ok=True)
    active={};start_wall={};history=deque();prior_launch=-float('inf');prior_drain=-float('inf')
    last_progress=-1.;at_launch=0;peak=10.;completed_once=False;last_print=0
    recent_crashes=deque();rate_before_add=None
    total=sum(1 for unused in (H/'plan.jsonl').open());last_count=-1
    psutil.cpu_percent(None)
    try:
        while True:
            now=time.monotonic();n=sum(1 for unused in (H/'receipts').glob('*.json'))
            failures=list((H/'errors').glob('*.json'))
            if n!=last_count:
                last_count=n;last_progress=now
                if n>0:completed_once=True
            for slot,proc in list(active.items()):
                result=proc.poll()
                if result is None:continue
                del active[slot];del start_wall[slot]
                planned=(CONTROL/f'retire_{slot}').exists()
                if result!=0 and not planned:recent_crashes.append(now)
                event('worker_exit',slot=slot,returncode=result,planned=planned)
            while recent_crashes and now-recent_crashes[0]>300:recent_crashes.popleft()
            if len(recent_crashes)>=6:raise RuntimeError('Repeated native process startup failures; inspect worker logs')
            retry_limit=[]
            for err in failures:
                try:
                    if json.loads(err.read_bytes()).get('attempts',0)>=3:retry_limit.append(err.stem)
                except OSError:pass
            if retry_limit and n+len(retry_limit)>=total:
                raise RuntimeError('Unresolved reproducible native failures: '+','.join(retry_limit))
            if n==total:
                for slot in active:
                    if not (CONTROL/f'retire_{slot}').exists():retire(slot,'all_receipts_present')
                if not active:break
                time.sleep(POLL);continue
            if (H/'STOP').exists():raise RuntimeError('Operator STOP marker')
            worker_rss={slot:tree_memory(proc.pid) for slot,proc in active.items()}
            if worker_rss:peak=max(peak,max(worker_rss.values()))
            avail=psutil.virtual_memory().available/GIB
            idle_cores=HOST_CORES*(1-psutil.cpu_percent(None)/100.)
            load=os.getloadavg()[0]
            press=pressure('memory');io=pressure('io')
            gpus=gpu_free()
            future_mem=max(10.,1.15*peak)
            history.append((now,n))
            while len(history)>2 and history[1][0]<now-180:history.popleft()
            delta=history[-1][0]-history[0][0]
            throughput=(n-history[0][1])*60/max(1.,delta)
            waiting=[s for s in active if (CONTROL/f'retire_{s}').exists()]
            if now-last_print>=60:
                event('heartbeat',accepted=n,workers=len(active),draining=waiting,available_gib=round(avail,1),reserve_gib=round(RESERVE,1),
                    peak_worker_rss_gib=round(peak,1),idle_logical_cpus=round(idle_cores,1),load_1m=round(load,1),
                    memory_pressure_pct=press,io_pressure_pct=io,recent_scenes_per_min=round(throughput,2))
                last_print=now
            # A severe external memory event takes priority over finishing a scene; a partial
            # scene has no receipt and is safely overwritten on its next attempt.
            if active and avail<8. and now-prior_drain>15:
                slot=max(active,key=lambda s:tree_memory(active[s].pid))
                retire(slot,'emergency_memory');stop_process(active[slot]);prior_drain=now
            elif active and not waiting and now-prior_drain>30 and (avail<RESERVE*.8 or press>8 or (idle_cores<4 and load>1.15*HOST_CORES)):
                slot=max(active,key=lambda s:tree_memory(active[s].pid))
                retire(slot,'shared_host_pressure');prior_drain=now
            else:
                interval=40 if len(active)<4 else (85 if len(active)<8 else 120)
                warm=lambda s: (CONTROL/f'warm_{s}.json').exists() and (CONTROL/f'warm_{s}.json').stat().st_mtime>=start_wall[s]
                cold=[s for s in active if not warm(s)]
                warm_count=len(active)-len(cold)
                cold_reserve=sum(max(0.,future_mem-worker_rss[s]) for s in cold)
                ample=avail>=max(2.*RESERVE+6.*future_mem,160.) and idle_cores>HOST_CORES*.30 and io<18. and press<1. and load<.90*HOST_CORES
                if ample:
                    # One first verified worker, then 2, 3, or at most 6 concurrent cold
                    # starts according to observed warm capacity. Forecast RAM for every
                    # in-flight Kit in addition to the new admission.
                    cold_limit=min(6,max(2,warm_count))
                    cold_ok=not active or (completed_once and warm_count>0 and len(cold)<cold_limit)
                    interval=12 if warm_count<8 else 20
                else:
                    cold_ok=not active or (completed_once and n>at_launch and not cold)
                # If extra workers stop increasing throughput, wait until load/IO drops or a
                # longer measurement window accumulates before admitting another process.
                if len(active)>=5 and rate_before_add and throughput<.90*rate_before_add:interval=max(interval,240)
                host_ok=(avail>=RESERVE+cold_reserve+future_mem and idle_cores>=max(8,HOST_CORES*.12)
                    and load<=1.05*HOST_CORES and press<=3. and io<25.)
                if len(active)<16 and not waiting and cold_ok and host_ok and now-prior_launch>=interval and now-prior_drain>75:
                    options=[s for s in range(SHARDS) if s not in active and s%4 in gpus and gpus[s%4][0]>=8. and gpus[s%4][1]<85]
                    if options:
                        slot=min(options,key=lambda s:(sum(t%4==s%4 for t in active),s))
                        marker=CONTROL/f'retire_{slot}'
                        if marker.exists():marker.unlink()
                        with (LOG/f'worker_{slot}.log').open('ab') as stream:
                            proc=subprocess.Popen(['bash',str(H/'launch.sh'),str(slot),str(SHARDS)],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                        active[slot]=proc;start_wall[slot]=time.time();(LOG/f'worker_{slot}.pid').write_text(str(proc.pid)+'\n')
                        prior_launch=now;at_launch=n;rate_before_add=throughput
                        event('admit_one',slot=slot,pid=proc.pid,accepted=n,available_gib=round(avail,1),forecast_worker_gib=round(future_mem,1),reserved_for_existing_cold_gib=round(cold_reserve,1),resource_rich=bool(ample),warm=warm_count,cold=len(cold))
            time.sleep(POLL)
    finally:
        for slot,proc in active.items():
            retire(slot,'dispatcher_exit')
    event('native_population_complete',scenes=total)
if __name__=='__main__':main()

