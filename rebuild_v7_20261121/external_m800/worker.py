"""Wait for both main receipts, run independent native checks, then forward-only scoring."""
from pathlib import Path
import datetime
import fcntl
import os
import subprocess
import sys
import time
import traceback
from evidence import H,R,guard,load,plans,receipts,sha,stamp,write

def run(command,name):
    stamp_time=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    p=H/'logs'/(name+'_'+stamp_time+'.log')
    with p.open('wb') as out:
        done=subprocess.run(command,cwd=R.parent,stdout=out,stderr=subprocess.STDOUT)
    print(name,'exit',done.returncode,p,flush=True)
    return done.returncode

def physical_failure():
    file=H/'qualification/FAILED.json'
    if not file.is_file():return False
    failure=load(file);msg=failure['message'];typ=failure['type']
    patterns=('Native shape count or joint names differ','Native rigid-body masses','Native gravity/Jacobian mismatch','all-link PoE disagreement','Unexpected multi-DOF coupling','No native cooked hulls','invalid native convex','Source asset fingerprint mismatch','Incorrect TCP','Unresolved end-effector frame','TCP transform differs','Invalid registered six-axis chain')
    return (typ in ('ValueError','RuntimeError') and any(p in msg for p in patterns)) or (typ=='AssertionError' and 'Not equal to tolerance' in msg)

def excluded():
    err=load(H/'qualification/FAILED.json')
    lines=['## 历史 43 款之外的 FANUC M-800/60-20B','','本型号的原生物理资格校验未通过。6 个事前登记安装的预测性能未计入主实验或附加评估。','','原生资格校验返回以下错误。','',str(err['type'])+' — '+str(err['message']),'']
    (H/'RESULTS.md').write_text('\n'.join(lines))
    stamp('excluded_by_native_qualification',dict(actual_installations=0,reason=err['message'],exception_type=err['type']))

def main():
    with (H/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (H/'COMPLETE.json').exists():return
        while not all((R/n).is_file() and (R/n).stat().st_size for n in ('training/COMPLETE.json','studies/receipt.json')):
            time.sleep(30)
        guard()
        if not (H/'qualification/PASSED.json').exists():
            for attempt in range(2):
                failure=H/'qualification/FAILED.json'
                if failure.exists():failure.replace(H/'logs'/('previous_qualification_failure_'+str(time.time_ns())+'.json'))
                run(['bash',str(H/'native.sh'),'qualify'],'qualify')
                if (H/'qualification/PASSED.json').exists():break
                if physical_failure():
                    excluded()
                    return
                time.sleep(10)
            else:raise RuntimeError('Native launch or engineering error in qualification; see logs')
        for attempt in range(3):
            gen=H/'generated/receipts'
            if len(list(gen.glob('*.json')))==6:break
            run(['bash',str(H/'native.sh'),'generate'],'generate')
            if len(list(gen.glob('*.json')))==6:break
            time.sleep(5)
        count=receipts()
        if count<=0:raise ValueError('No admissible externally generated queries')
        code=run([sys.executable,str(H/'score.py')],'scoring')
        if code!=0 or not (H/'COMPLETE.json').exists():raise RuntimeError('External scoring failed; see scoring log')
if __name__=='__main__':
    try:main()
    except Exception as exc:
        write(H/'REQUIRES_RECOVERY.json',dict(time=datetime.datetime.now().astimezone().isoformat(),type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
