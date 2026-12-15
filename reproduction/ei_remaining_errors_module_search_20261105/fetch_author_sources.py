from pathlib import Path
import urllib.request,json,hashlib
H=Path(__file__).resolve().parent;D=H/'author_sources';D.mkdir(exist_ok=True);manifest=[]
def get(url,name,limit=1200000):
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'EI-static-module-research'}),timeout=25) as f:b=f.read(limit+1)
  assert len(b)<=limit,'SOURCE_TOO_LARGE'
  with (D/name).open('xb') as f:f.write(b)
  manifest.append(dict(url=url,file=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),state='DOWNLOADED_NOT_EXECUTED'));return b
 except Exception as e:manifest.append(dict(url=url,state='NOT_VERIFIED',error=str(e)));return None
for tag,repo in [('FGDL','lxz8763/FGDL-Fundus'),('RIMA','Qinkaiyu/RIMA')]:
 info=get(f'https://api.github.com/repos/{repo}',tag+'_repo.json')
 if info is None:continue
 branch=json.loads(info)['default_branch'];c=get(f'https://api.github.com/repos/{repo}/commits/{branch}',tag+'_commit.json')
 if c is None:continue
 rev=json.loads(c)['sha'];tree=get(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1',tag+'_tree.json')
 if tree is None:continue
 get(f'https://raw.githubusercontent.com/{repo}/{rev}/README.md',tag+'_README.md')
 files=[x for x in json.loads(tree)['tree'] if x['type']=='blob' and x['path'].endswith('.py')]
 chosen=[x for x in files if any(s in x['path'].lower() for s in ['model','network','net.py','fusion','cmsa','gradient','train'])]
 for x in chosen[:8]:
  if x.get('size',0)<=1200000:get(f'https://raw.githubusercontent.com/{repo}/{rev}/'+x['path'],tag+'__'+x['path'].replace('/','__'))
get('https://papers.miccai.org/miccai-2026/paper/3644_paper.pdf','FGDL2026.pdf',3500000)
get('https://arxiv.org/html/2507.04999','RIMA2025.html',1800000)
with (H/'author_source_manifest.json').open('x',encoding='utf-8') as f:json.dump(manifest,f,ensure_ascii=False,indent=2)
print(json.dumps(manifest,ensure_ascii=False))
