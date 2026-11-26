"""Acquire the authors' public original CSVs and metadata reproducibly."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
RAW=HERE/"raw"
DOI="10.57745/DWUC0H"
API="https://entrepot.recherche.data.gouv.fr/api"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fetch(url,target):
    if target.exists():return
    tmp=target.with_suffix(".download")
    subprocess.run(["curl","-fsSL","--retry","3","--max-time","40",url,"-o",str(tmp)],check=True)
    tmp.replace(target)
def acquire():
    RAW.mkdir(exist_ok=True)
    meta=RAW/"dataverse_metadata.json"
    fetch(API+"/datasets/:persistentId/?persistentId=doi:"+DOI,meta)
    fetch("https://api.datacite.org/dois/"+DOI,RAW/"datacite.json")
    d=json.loads(meta.read_bytes())["data"]["latestVersion"]
    assert (d["versionNumber"],d["versionMinorNumber"])==(2,3)
    keep={"subworkspace_1.csv","subworkspace_2.csv","read_dataset.py","README.md"}
    values={}
    for f in d["files"]:
        info=f["dataFile"]; name=info.get("originalFileName",f["label"])
        if name not in keep:continue
        path=RAW/name
        url=API+f'/access/datafile/{info["id"]}?format=original'
        fetch(url,path)
        values[name]={"sha256":sha(path),"bytes":path.stat().st_size,"url":url,"repository_metadata":info}
    assert set(values)==keep
    receipt={"dataset_doi":DOI,"version":"2.3","license":d["license"],"data_files":values,
             "metadata_sha256":sha(meta),"datacite_sha256":sha(RAW/"datacite.json")}
    target=HERE/"data_origin.json"
    if target.exists():assert json.loads(target.read_bytes())==receipt
    else:target.write_text(json.dumps(receipt,indent=2)+"\n")
if __name__=="__main__":acquire()

