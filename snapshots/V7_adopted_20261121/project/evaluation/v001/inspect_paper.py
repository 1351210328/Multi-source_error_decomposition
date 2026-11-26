from pathlib import Path
import xml.etree.ElementTree as ET,zipfile
import hashlib,json
source=next(Path('../../sources').glob('04*/*.docx'))
with zipfile.ZipFile(source) as f:
 root=ET.fromstring(f.read('word/document.xml'))
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
def txt(x):return ''.join(t.text or '' for t in x.findall('.//w:t',ns))
items=[];tabno=0
for idx,x in enumerate(root.find('w:body',ns)):
 if x.tag.endswith('}p'):
  items.append(f'{idx}: {txt(x)}')
 elif x.tag.endswith('}tbl'):
  tabno+=1
  items.append(f'=== TableBlock {tabno} ===')
  items +=[' | '.join(txt(c) for c in r.findall('w:tc',ns)) for r in x.findall('w:tr',ns)]
Path('paper_extracted.txt').write_text('\n'.join(items))
print(source.name, hashlib.sha256(source.read_bytes()).hexdigest(),len(items))
