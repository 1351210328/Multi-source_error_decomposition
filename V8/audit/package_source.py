"""Build a portable source snapshot, distinct from the full native assets/data held under V8."""
from pathlib import Path
import os,tarfile,hashlib,json
H=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<19),b''):h.update(chunk)
    return h.hexdigest()
def main():
    out=H/'release';out.mkdir(exist_ok=True)
    ignore={'__pycache__','cache','tmp','portable','runtime','logs','cells','states','ledger','archives','archive','nominal_assets','arrays','receipts','claims','checks','errors','rejections','generated','candidates','evaluation','results','release','control','data','scenes','locks'}
    files=[]
    for root,dirs,ls in os.walk(H):
        dirs[:]=sorted(d for d in dirs if d not in ignore)
        base=Path(root)
        for name in sorted(ls):
            p=base/name
            source=(p.suffix in ('.py','.sh') or p==H/'scripts/network_python')
            raw=(p.is_relative_to(H/'real/registered/external/raw') or p.is_relative_to(H/'real/raw') or p.is_relative_to(H/'real/registered/v001/kuka_nominal'))
            baseline=p.is_relative_to(H/'benchmarks/gtpn64')
            config=(name in ('coefficients.json','registry.json','training_protocol.json','manifest.json','SCORE_DESIGN.json','DESIGN.json','plan.jsonl','README.md','gates.json') or p.is_relative_to(H/'real/references'))
            if source or raw or baseline or config:files.append(p)
    files+= [H/'training/best.pt',H/'training/release.json',H/'training/data_lock.json',H/'training/train_prior.json',H/'protocol/TRAINING_REQUEST.md']
    files=sorted(set(files));manifest={str(p.relative_to(H)):sha(p) for p in files}
    path=out/'source_and_weights.tar.gz';tmp=path.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as tar:
        for p in files:tar.add(p,'V8/'+str(p.relative_to(H)),recursive=False)
    tmp.replace(path)
    with tarfile.open(path,'r:gz') as tar:
        matches={str(Path(x.name).relative_to('V8')):hashlib.sha256(tar.extractfile(x).read()).hexdigest() for x in tar.getmembers()}
    assert matches==manifest
    (out/'files.json').write_text(json.dumps(manifest,sort_keys=True,indent=1))
    seal=dict(sha256=sha(path),included_files=len(files),weights=manifest['training/best.pt'],catalog_sha256=sha(out/'files.json'),bytes=path.stat().st_size,
              dependencies='V8/generation/nominal_assets and generated datasets remain in V8; Isaac Sim runtime and genshin interpreter are environment dependencies')
    (out/'bundle.json').write_text(json.dumps(seal,indent=2));print(seal)
if __name__=='__main__':main()

