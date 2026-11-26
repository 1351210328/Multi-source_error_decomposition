from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from struct import pack_into,unpack_from
import os,fcntl,time
archive=Path(__file__).resolve().parents[1]
project=archive.parents[1]
areas=('experiments/world_sources_v4','production','experiments/source_refinement_v3','experiments/top_tier_v1')
items=[]
seen=set()
for area in areas:
    for f in (archive/'project'/area).rglob('*'):
        if not f.is_file() or f.stat().st_size<128*1024: continue
        for path in (f,project/f.relative_to(archive/'project')):
            stat=path.stat()
            key=(stat.st_dev,stat.st_ino)
            if key not in seen:
                seen.add(key); items.append(path)
def ext(path):
    fd=os.open(path,os.O_RDONLY)
    try:
        buf=bytearray(88); pack_into('=QQIIII',buf,0,0,0xffffffffffffffff,0,0,1,0)
        fcntl.ioctl(fd,0xC020660B,buf)
        return (unpack_from('=Q',buf,40)[0],path)
    finally:os.close(fd)
with ThreadPoolExecutor(4) as ex: locations=sorted(ex.map(ext,items))
print('mapped',len(locations),flush=True)
def warm(pair):
    size=0
    with pair[1].open('rb') as f:
        while b:=f.read(1024*1024):size+=len(b)
    return size
with ThreadPoolExecutor(3) as ex:
    total=0
    for i,b in enumerate(ex.map(warm,locations),1):
        total+=b
        if i%1000==0: print(i,total,flush=True)
print('finished',len(locations),total,flush=True)
