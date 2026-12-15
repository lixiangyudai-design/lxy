"""Additional multilabel calibration / agreement metrics; use sealed forecasts only."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import cohen_kappa_score
H=Path.cwd()
lock=json.loads((H/'adaptation_lock.json').read_text(encoding='utf-8'))
archive=H/'sealed_test_logits.npz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==lock['logits_sha256']
cohort=json.loads((H/'cohort.json').read_text(encoding='utf-8'))
with (H/'test_all_8_metrics.csv').open(encoding='utf-8-sig',newline='') as f: prior={r['arm']:r for r in csv.DictReader(f)}
with (H/'test_all_11_labels.csv').open(encoding='utf-8-sig',newline='') as f: ref={(r['arm'],r['label']):r for r in csv.DictReader(f)}
overall=[]; labels=[]
with np.load(archive,allow_pickle=False) as z:
 ii=z['indices']; assert len(ii)==122 and all(cohort[i]['role']=='test' for i in ii)
 y=np.array([cohort[i]['y'] for i in ii],dtype=np.int64)
 for arm,t in sorted(lock['thresholds'].items()):
  p=expit(z[arm].astype(np.float64));d=(p>=np.array(t)).astype(np.int64)
  assert int((y==d).all(1).sum())==int(prior[arm]['exact'])
  ee=[];kk=[]
  for j,L in enumerate(lock['labels']):
   b=np.minimum((p[:,j]*15).astype(int),14)
   e=float(np.abs(np.bincount(b,weights=y[:,j]-p[:,j],minlength=15)).sum()/len(y))
   g=float(cohen_kappa_score(y[:,j],d[:,j],labels=[0,1]))
   assert np.isfinite(g)
   assert int((d[:,j]*y[:,j]).sum())==int(ref[arm,L]['TP'])
   ee.append(e);kk.append(g)
   labels.append(dict(arm=arm,label=L,Kappa=g,ECE15=e))
  row=dict(arm=arm,MacroKappa=float(np.mean(kk)),MacroECE15=float(np.mean(ee)))
  overall.append(row)
for file,rows in [('test_supplement_macro_kappa_ece.csv',overall),('test_supplement_label_kappa_ece.csv',labels)]:
 with (H/file).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in overall:print(f"{r['arm']} {r['MacroKappa']:.4f} {100*r['MacroECE15']:.2f}%")