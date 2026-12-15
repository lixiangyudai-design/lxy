"""Freeze a grouped 11-label TOPCON protocol before any model prediction."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
H=Path(__file__).resolve().parent
D=Path(sys.argv[1])
C=('Normal','dAMD','wAMD','DR','CSC','PED','MEM','FLD','EXU','CNV','RVO')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(n,x):
    with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,allow_nan=False)
def cells(n):
    with (D/f'{n}_labels.csv').open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f);assert r.fieldnames==['Image',*C]
        return {x['Image']:[int(x[k]) for k in C] for x in r}
fs,os=cells('fundus'),cells('oct')
ff,of=({v.stem:v.relative_to(D).as_posix() for v in (D/f'{m}_images').iterdir() if v.is_file()} for m in ('fundus','oct'))
assert set(ff)==set(fs) and set(of)==set(os)
bag=defaultdict(list)
for k in os:
    key,s=k.rsplit('-',1);assert s.isdigit();bag[key].append(k)
keys=sorted(set(fs)&set(bag))
rows=[]
for key in keys:
    patient,eye,scan=key.split('-')
    assert eye in ('L','R') and patient.isdigit() and scan.isdigit()
    z=fs[key];assert any(z) and all(v in (0,1) for v in z) and all(z==os[u] for u in bag[key])
    rows.append(dict(id=key,patient=patient,eye=eye,cfp=ff[key],oct=sorted(of[u] for u in bag[key]),y=z))
assert len(rows)==798
patients=sorted({r['patient'] for r in rows})
assert len(patients)==198
ps={p:i for i,p in enumerate(patients)}
a=np.zeros((len(patients),len(C)+1))
for r in rows:a[ps[r['patient']]]+=np.array([1,*r['y']])
support=np.column_stack((a[:,0],a[:,1:]>0))
P=len(patients);S=3;L=a.shape[1];N=P*S+S*L
target=(138,30,30); roles=('train','validation','test')
eq=[];low=[];high=[]
def rule(q,l,u):eq.append(q);low.append(l);high.append(u)
def empty():return np.zeros(N)
for p in range(P):
 q=empty();q[p::P][:S]=1;rule(q,1,1)
weights=np.zeros(N)
# Tiny hash-based deterministic tie breaker. No score-based selection.
for s in range(S):
 q=empty();q[s*P:(s+1)*P]=1;rule(q,target[s],target[s])
 for p,i in ps.items():weights[s*P+i]=int(hashlib.sha256(f'20261123/{s}/{p}'.encode()).hexdigest()[:8],16)/2**32*1e-6
 for j in range(1,L):
  q=empty();q[s*P:(s+1)*P]=support[:,j];rule(q,2 if s else 3,np.inf)
 for j in range(L):
  q=empty();q[s*P:(s+1)*P]=a[:,j]
  v=S*P+s*L+j;t=a[:,j].sum()*target[s]/P
  q[v]=-1;rule(q,-np.inf,t)
  q=-q;q[v]=-1;rule(q,-np.inf,-t)
  weights[v]=1/max(t,1)
sol=milp(weights,integrality=np.r_[np.ones(P*S),np.zeros(S*L)],bounds=Bounds(np.zeros(N),np.r_[np.ones(P*S),np.full(S*L,np.inf)]),
            constraints=LinearConstraint(np.stack(eq),low,high),options={'time_limit':12,'mip_rel_gap':0.015})
assert sol.x is not None,sol.message
take=np.rint(sol.x[:P*S]).reshape(S,P).astype(int)
assert np.all(take.sum(0)==1) and np.array_equal(take.sum(1),target)
for r in rows:r['role']=roles[take[:,ps[r['patient']]].argmax()]
s={}
files=set()
for j,role in enumerate(roles):
 rr=[r for r in rows if r['role']==role]; pp={r['patient'] for r in rr}
 seen={x for r in rr for x in [r['cfp'],*r['oct']]}
 assert not files&seen;files|=seen
 sup=dict(zip(C,np.sum([r['y'] for r in rr],axis=0).tolist()))
 pu={c:len({r['patient'] for r in rr if r['y'][i]}) for i,c in enumerate(C)}
 assert all(x>=(3 if j==0 else 2) for x in pu.values())
 s[role]=dict(records=len(rr),patients=len(pp),positive_exams=sup,positive_patients=pu,
    multilabel=sum(sum(r['y'])>1 for r in rr),multi_OCT=sum(len(r['oct'])>1 for r in rr))
# Exact duplicate prevention on the selected images across patient partitions.
ledger={};digests={}
for r in rows:
 for n in [r['cfp'],*r['oct']]:
  path=D/n;digest=sha(path)
  assert digests.setdefault(digest,r['role'])==r['role'],'Exact image duplicate crosses patient partitions'
  ledger[n]=dict(bytes=path.stat().st_size,sha256=digest)
dummy=H/'collections'/'topcon_frozen_export';dummy.mkdir(parents=True)
with (dummy/'anno.txt').open('x',encoding='utf-8',newline='\n') as f:
 for r in rows:f.write(r['cfp']+','+' '.join(r['oct'])+'\tno_amd\n')
dump('images.json',ledger)
dump('cohort.json',rows)
dump('split_receipt.json',dict(split=s,labels=C,cohort_sha256=sha(H/'cohort.json'),images_sha256=sha(H/'images.json'),
  dummy_annotation_sha256=sha(dummy/'anno.txt'),seed=20261123,
  source_labels={m:sha(D/f'{m}_labels.csv') for m in ('fundus','oct')},
  exact_pairing=798,unmatched_CFP_keys=len(fs)-len(keys),unmatched_OCT_keys=len(bag)-len(keys),
  files=len(ledger),bytes=sum(v['bytes'] for v in ledger.values()),solver_status=sol.message,
  model_forwards=0,optimized_parameters=0,old_mmc_test_access=False))
print(json.dumps(s,indent=2))