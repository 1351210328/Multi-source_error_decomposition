"""Cold-start inference from the published bundle outside the project path."""
import gzip,hashlib,json,os,subprocess,sys,tarfile,tempfile
from pathlib import Path
import numpy as np
from V8.real import tasks
H=Path(__file__).resolve().parents[1]
def validate():
    count=0;rows=[]
    with tempfile.TemporaryDirectory(prefix='verify-v8-bundle-',dir=H/'tmp') as td:
        dest=Path(td)
        with tarfile.open(H/'release/source_and_weights.tar.gz','r:gz') as t:
            for m in t.getmembers():
                if not m.isfile() or Path(m.name).is_absolute() or '..' in Path(m.name).parts or Path(m.name).parts[0]!='V8':raise ValueError(m.name)
            t.extractall(dest,filter='data')
        env=dict(os.environ, PYTHONNOUSERSITE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
        (dest/'V8/tmp').mkdir(exist_ok=True);(dest/'V8/cache').mkdir(exist_ok=True)
        for case in [('UR5',64,17,'local'),('W1',8,17,'local_unlabelled')]:
            public,*_=tasks.project(*case);source=dest/'public.json';source.write_text(json.dumps(public))
            out=dest/(tasks.key(*case)+'.json');subprocess.run([str(dest/'V8/scripts/network_python'),'-m','V8.predict',str(source),str(out)],cwd=dest,env=env,check=True)
            reply=json.loads(out.read_bytes());name=tasks.key(*case)
            with np.load(H/'real/results/cells'/(name+'.npz')) as ref:
                np.testing.assert_allclose(np.asarray(reply['total']),ref['total'],rtol=0,atol=1e-11)
                np.testing.assert_allclose(np.asarray(reply['parts']),ref['parts'],rtol=0,atol=1e-11)
                assert reply['frame']=='world' and len(reply['completion']['queries'])==len(ref['query'])
                rows.append(dict(case=name,queries=len(ref['query']),max_total_delta=float(np.max(abs(np.asarray(reply['total'])-ref['total']))),max_source_delta=float(np.max(abs(np.asarray(reply['parts'])-ref['parts'])))))
    (H/'release/isolated_replay.json').write_text(json.dumps(dict(cases=rows,interpreter=sys.executable,isolation='clean temporary extraction; PYTHONPATH removed; only standard environment and package files'),indent=2))
    return rows
if __name__=='__main__':print(validate())

