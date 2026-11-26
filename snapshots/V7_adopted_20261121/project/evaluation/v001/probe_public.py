"""Read-only candidate source audit; identities must match documented source models."""
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.request import Request, urlopen
targets={'kroshu/kuka_robot_descriptions':'master','ros-industrial/kuka_experimental':'melodic-devel','ros-industrial/kuka':'kinetic-devel','IFL-CAMP/iiwa_stack':'master','ros-industrial-attic/kuka_experimental':'hydro-devel','ros-industrial/robotics_support':'master'}
def fetch(url):
    return json.load(urlopen(Request(url,headers={'User-Agent':'academic-model-audit'}),timeout=12))
def probe(arg):
    name,ref=arg
    try:
        root=fetch('https://api.github.com/repos/'+name)
        if root.get('default_branch'):ref=root['default_branch']
        tree=fetch('https://api.github.com/repos/'+name+'/git/trees/'+ref+'?recursive=1')
        found=[v['path'] for v in tree['tree'] if any(k in v['path'].lower() for k in ['2700','3100','3330']) and v['path'].split('.')[-1] in ('xacro','urdf','yaml','yml','xml','md')]
        return name,ref,tree['sha'],found
    except Exception as e:
        return name,ref,'unavailable',str(e)
with ThreadPoolExecutor(max_workers=6) as pool:
    print(json.dumps(list(pool.map(probe,targets.items())),indent=1))
