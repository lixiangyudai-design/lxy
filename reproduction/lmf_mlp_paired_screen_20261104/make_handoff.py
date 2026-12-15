from pathlib import Path
import hashlib,json,zipfile
import torch
H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,allow_nan=False)
d=read(H/'completed.json');s=read(H/'started.json')
assert d['state']=='completed' and (H/'exit.txt').read_text().strip()=='0' and not (H/'failed.json').exists()
assert not Path('/proc/'+str(s['pid'])).exists()
checks=[]
for group in ['LMF','MLP']:
 g=d['groups'][group];p=Path(g['selected_checkpoint']);assert sha(p)==g['selected_checkpoint_sha256']
 cp=torch.load(p,map_location='cpu',weights_only=True);state=cp['head_state'];assert cp['group']==group and cp['step']==g['selected_step']
 shapes=({'factor_f':[4,769,4],'factor_o':[4,769,4],'rank_weights':[1,4],'bias':[1,4]} if group=='LMF' else {'0.weight':[16,1536],'0.bias':[16],'2.weight':[4,16],'2.bias':[4]})
 assert set(state)==set(shapes) and all(list(v.shape)==shapes[n] and torch.isfinite(v).all() for n,v in state.items())
 assert sum(v.numel() for v in state.values())=={'LMF':24616,'MLP':24660}[group]
 checks.append(dict(group=group,selected_step=cp['step'],sha256=sha(p),parameters=sum(v.numel() for v in state.values()),all_finite_shapes_correct=True,CPU_only=True))
save('checkpoint_CPU_check.json',dict(state='PASS',checks=checks))
files=[p for p in H.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['delivery.zip','remote_delivery_manifest.json']]
manifest=dict(state='completed',exit0=True,pid=s['pid'],pid_exited=True,files={p.relative_to(H).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in files})
save('remote_delivery_manifest.json',manifest)
with zipfile.ZipFile(H/'delivery.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
 for p in files+[H/'remote_delivery_manifest.json']:z.write(p,p.relative_to(H).as_posix())
print(json.dumps(dict(state='PACKAGED_NEW_TASK_ONLY',bytes=(H/'delivery.zip').stat().st_size,sha256=sha(H/'delivery.zip'),files=len(files),checkpoints=checks,LMF_candidate=d['LMF_candidate'])))
