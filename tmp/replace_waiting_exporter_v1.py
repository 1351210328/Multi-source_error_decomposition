import os,signal,sys,time
from pathlib import Path
root=Path.cwd()
if (root/"experiments/final_protocol_v1/selected.json").exists():raise SystemExit("Selection already arrived")
pid=int((root/"logs/portable_deployment_release.pid").read_text())
proc=Path("/proc")/str(pid)
if not proc.exists() or not os.path.samefile(proc/"cwd",root):raise RuntimeError("Different process cwd")
args=(proc/"cmdline").read_bytes().split(b"\x00")
if len(args)!=4 or args[1:]!=[b"-u",b"inference/export_selected.py",b""] or b"/genshin/bin/python" not in args[0]:raise RuntimeError("Different process args")
os.kill(pid,signal.SIGTERM)
for _ in range(40):
    if not proc.exists() or ") Z " in (proc/"stat").read_text():break
    time.sleep(.1)
else:raise RuntimeError("Original waiting exporter did not exit")

