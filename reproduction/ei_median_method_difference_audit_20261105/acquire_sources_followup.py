from pathlib import Path
import urllib.request,json,hashlib
H=Path(__file__).resolve().parent;D=H/'literature_sources';records=[]
sources=[('https://raw.githubusercontent.com/qurAI-amsterdam/ubix-for-reliable-classification/fe6689d14a0ac08c315a98dbd014fe2ac053ceaa/ubix/ubix_class.py','UBIX_ubix_class.py'),('https://raw.githubusercontent.com/qurAI-amsterdam/ubix-for-reliable-classification/fe6689d14a0ac08c315a98dbd014fe2ac053ceaa/ubix/models/mil.py','UBIX_mil.py'),('https://arxiv.org/html/2302.03116','UBIX_preprint.html')]
for url,name in sources:
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'EI-readonly-method-audit'}),timeout=30) as f:data=f.read(3000001)
  assert len(data)<=3000000
  with (D/name).open('xb') as f:f.write(data)
  records.append(dict(url=url,file=name,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),status='FETCHED_NOT_EXECUTED'))
 except Exception as e:records.append(dict(url=url,status='NOT_VERIFIED',error=str(e)))
with (H/'literature_source_manifest_followup.json').open('x') as f:json.dump(records,f,indent=2)
print(json.dumps(records))
