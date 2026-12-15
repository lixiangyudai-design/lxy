"""Independent arithmetic replay, without PyTorch, training or EI evaluation."""
from pathlib import Path
import csv,hashlib,json,datetime,math
import numpy as np
O=Path(__file__).resolve().parent;R=O/'runtime'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with np.load(R/'small_numeric_fixture.npz',allow_pickle=False) as a:z={k:a[k] for k in a.files}
def mlp(x,i,branch):
    k=f'state__psi.blocks.{i}.{branch}.layers.'
    return np.maximum(x@z[k+'0.weight'].T+z[k+'0.bias'],0)@z[k+'2.weight'].T+z[k+'2.bias']
def block(x,i,inverse=False):
    mask=z['mask__'+str(i)];a=x[...,mask];b=x[...,~mask]
    if inverse:b=b-mlp(a,i,'G');a=a-mlp(b,i,'F')
    else:a=a+mlp(b,i,'F');b=b+mlp(a,i,'G')
    y=np.empty_like(x);y[...,mask]=a;y[...,~mask]=b;return y
encoded=block(block(z['x'],0),1);mu=encoded.mean(1)
out=block(block(mu,1,True),0,True)
error=float(np.max(np.abs(out-z['out'])));assert error<1e-12
inverse=block(block(encoded,1,True),0,True)
inverse_error=float(np.max(np.abs(inverse-z['x'])));assert inverse_error<1e-12
g=list(csv.DictReader((R/'gradient_tests.csv').open(encoding='utf-8-sig')));groups=[]
for key in sorted({(a['source'],a['dtype'],a['K']) for a in g}):
    rows=[a for a in g if (a['source'],a['dtype'],a['K'])==key and a['parameter']!='INPUT']
    assert len(rows)==16 and all(math.isfinite(float(a['norm'])) for a in rows)
    groups.append(dict(source=key[0],dtype=key[1],K=int(key[2]),parameter_gradient_norm=math.sqrt(sum(float(a['norm'])**2 for a in rows)),max_abs=max(float(a['max_abs']) for a in rows),exact_zero_tensors=[a['parameter'] for a in rows if float(a['norm'])==0]))
params=list(csv.DictReader((R/'parameter_counts.csv').open(encoding='utf-8-sig')))
assert sum(int(a['parameters']) for a in params)==395264
manifest=read(O/'input_manifest.json');protected=[]
for name,h in manifest.items():
    actual=sha(Path(name));assert actual==h,name
    protected.append(dict(path=name,sha256_before=h,sha256_after=actual,unchanged=True))
write(O/'independent_numeric_review.json',dict(time=datetime.datetime.now().isoformat(),numpy_version=np.__version__,torch_imported=False,method='Independent NumPy MLP/additive-coupling forward/inverse replay of synthetic fixture',output_max_abs_error=error,inverse_max_abs_error=inverse_error,parameter_count_verified=395264,gradient_groups=groups,all_protected_input_hashes_unchanged=True))
write(O/'protected_inputs_after.json',protected)
print(json.dumps(dict(numpy_replay_max_abs=error,numpy_inverse_max_abs=inverse_error,parameter_count=395264,protected_inputs_unchanged=len(protected))))
