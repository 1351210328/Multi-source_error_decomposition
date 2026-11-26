"""Freeze the USD composition and registered collision assets, using OpenUSD from Isaac Sim."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json, shutil, sys
from pxr import Sdf, UsdUtils

H=Path(__file__).resolve().parent
STACK=H.parents[2]
EXE=STACK/'isaac-sim'
SOURCE=STACK/'isaac-sim-assets'
DEST=H/'nominal_assets'
ROBOTS=SOURCE/'Assets/Isaac/6.0/Isaac/Robots'
def digest(p):
    h=sha256()
    with p.open('rb') as f:
        while buf:=f.read(4*1024*1024):h.update(buf)
    return h.hexdigest()
def main():
    reg=json.loads((H/'native/registry.json').read_bytes())['models']
    files={};by={};graphics={};unresolved={}
    for rec in reg:
        key=rec['key'];f=ROBOTS/rec['asset_relative_path']
        assert digest(f)==rec['asset_sha256']
        layers,assets,unknown=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(f)))
        resolved={Path(l.realPath).resolve() for l in layers if l.realPath}|{Path(s).resolve() for s in assets}
        assert f.resolve() in resolved
        names=[]
        for item in sorted(resolved):
            relative=item.relative_to(SOURCE)
            dest=DEST/'isaac_assets'/relative
            if not dest.is_file():
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(item,dest)
            sh=digest(item);assert digest(dest)==sh
            files[str(relative)]=sh;names.append(str(relative))
        by[key]=names
        for val in unknown:
            token=str(val)
            if token not in graphics and token not in unresolved:
                choices=sorted((EXE/'kit/mdl').rglob(Path(token).name))
                if token.endswith('.mdl') and choices:
                    graphics[token]={'file':str(choices[0].relative_to(EXE)),'sha256':digest(choices[0])}
                else:unresolved[token]=[key]
            elif token in unresolved:unresolved[token].append(key)
    props={}
    for sub in ('third_party','collision_assets','tool_pair_evidence','visual_wrist_assets'):
        for p in (DEST/sub).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and not p.suffix=='.pyc':
                k=str(p.relative_to(DEST));assert digest(p)==digest(H.parents[1]/'production'/k)
                props[k]=digest(p)
    result=dict(isaac_version=(EXE/'VERSION').read_text().strip(),isaac_python_sha256=digest(EXE/'python.sh'),
        registry_sha256=digest(H/'native/registry.json'),nominal_model_count=len(reg),relative_usd_paths_by_robot=by,
        shared_usd_roots={'active':str(SOURCE),'snapshot':'generation/nominal_assets/isaac_assets'},resolved_file_sha256=files,
        resolved_size_bytes=sum((DEST/'isaac_assets'/n).stat().st_size for n in files),standalone_unresolved=unresolved,
        mdl_tokens_resolved_in_kit=graphics,supporting_collision_assets_sha256=props)
    out=H.parent/'protocol'/'generation_assets.json';tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(out)
    print('models',len(by),'resolved',len(files),'bytes',result['resolved_size_bytes'],'unresolved',unresolved,'library_assets',len(props))
if __name__=='__main__':main()
