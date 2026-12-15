"""Targeted author-code/paper retrieval; never import/execute downloaded code."""
from pathlib import Path
import urllib.request,json,hashlib,time
H=Path(__file__).resolve().parent;D=H/'literature_sources';D.mkdir(exist_ok=True)
entries=[]
def fetch(url,name,cap=3500000):
 p=D/name
 if p.exists():raise FileExistsError(p)
 try:
  req=urllib.request.Request(url,headers={'User-Agent':'EI-readonly-method-audit','Accept':'application/vnd.github+json' if 'api.github' in url else '*/*'})
  with urllib.request.urlopen(req,timeout=35) as r:data=r.read(cap+1);status=r.status
  if len(data)>cap:raise ValueError('EXCEEDS_PREDECLARED_SMALL_SOURCE_LIMIT')
  p.write_bytes(data);entries.append(dict(url=url,file=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),status=status))
  return data
 except Exception as e:entries.append(dict(url=url,file=name,status='NOT_VERIFIED',error=str(e)));return None
for repo,tag in [('qurAI-amsterdam/ubix-for-reliable-classification','UBIX'),('rayhan-ahmed91/CEI-Net','CEI')]:
 raw=fetch('https://api.github.com/repos/'+repo,tag+'_repo.json')
 if raw is None:continue
 info=json.loads(raw);branch=info['default_branch'];commit=fetch(f'https://api.github.com/repos/{repo}/commits/{branch}',tag+'_commit.json')
 if commit is None:continue
 rev=json.loads(commit)['sha'];tree=fetch(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1',tag+'_tree.json')
 if tree is None:continue
 files=[x for x in json.loads(tree)['tree'] if x['type']=='blob']
 fetch(f'https://raw.githubusercontent.com/{repo}/{rev}/README.md',tag+'_README.md')
 if tag=='CEI':
  chosen=[x for x in files if x['path'].endswith('.ipynb')]
 else:
  chosen=[x for x in files if x['path'].endswith('.py') and any(k in x['path'].lower() for k in ['uncert','ubix.py','predict','pool','inference'])]
 for x in chosen[:12]:
  if x.get('size',0)>3500000:entries.append(dict(file=x['path'],status='NOT_VERIFIED',error='Too large'));continue
  fetch(f'https://raw.githubusercontent.com/{repo}/{rev}/'+urllib.parse.quote(x['path']),tag+'__'+x['path'].replace('/','__'))
papers=[('https://arxiv.org/html/2506.04566','DP_median_paper.html'),('https://proceedings.mlr.press/v80/yin18a/yin18a.pdf','Yin2018.pdf'),('https://pure.amsterdamumc.nl/ws/portalfiles/portal/152241894/Uncertainty-aware-multiple-instance-learning-for-reliable-classification.pdf','UBIX2024.pdf'),('https://papers.miccai.org/miccai-2026/1158-Paper2986.html','CEI_official.html')]
for url,name in papers:fetch(url,name)
with (H/'literature_source_manifest.json').open('x',encoding='utf-8') as f:json.dump(entries,f,ensure_ascii=False,indent=2)
print(json.dumps(entries,ensure_ascii=False))
