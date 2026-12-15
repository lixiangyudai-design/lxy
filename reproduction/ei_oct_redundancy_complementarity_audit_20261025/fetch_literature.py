"""Download only named primary method/code documents; never execute them."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,urllib.request
T=Path(__file__).resolve().parent/'literature_sources';T.mkdir(exist_ok=False)
urls={
 'MM_MIL_original.html':'https://arxiv.org/html/2109.12307v1',
 'LAF_model.py.txt':'https://raw.githubusercontent.com/DSAIL-SKKU/Lesion-Attentive-Fusion/main/laf_model.py',
 'LAF_README.md':'https://raw.githubusercontent.com/DSAIL-SKKU/Lesion-Attentive-Fusion/main/README.md',
 'LAF_CITATION.cff':'https://raw.githubusercontent.com/DSAIL-SKKU/Lesion-Attentive-Fusion/main/CITATION.cff',
 'AGDR_model.py.txt':'https://raw.githubusercontent.com/shuiguoc/AGDR-MIL/main/model.py',
 'AGDR_README.md':'https://raw.githubusercontent.com/shuiguoc/AGDR-MIL/main/README.md',
 'UD_MIL_institution.html':'https://researchportal.hkust.edu.hk/en/publications/ud-mil-uncertainty-driven-deep-multiple-instance-learning-for-oct/',
 'LAF_original.html':'https://www.nature.com/articles/s41598-026-64770-8',
 'AGDR_original.html':'https://www.sciencedirect.com/science/article/pii/S1746809426001801',
}
rows=[]
for name,url in urls.items():
 row=dict(name=name,url=url,time_utc=datetime.now(timezone.utc).isoformat())
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=12) as r:
   data=r.read();row.update(status=r.status,final_url=r.url,bytes=len(data),SHA256=hashlib.sha256(data).hexdigest())
  with (T/name).open('xb') as f:f.write(data)
 except Exception as e:row.update(status='NOT_FETCHED',error=f'{type(e).__name__}: {e}')
 rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
with (T/'retrieval_manifest.json').open('x',encoding='utf-8') as f:json.dump(rows,f,ensure_ascii=False,indent=2)
