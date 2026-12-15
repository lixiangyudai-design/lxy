"""CPU arithmetic on existing train-only Patch arrays; no model/torch imports."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,json,hashlib,time,traceback
H=Path(__file__).resolve().parent;R=H.parent;READ={};START=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def load(p):READ[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def arr(p):
 READ[str(p)]=sha(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def pack(n,**x):
 with (H/n).open('xb') as f:np.savez_compressed(f,**x)
def descriptor(x,Q,S,seed):
 t=x@Q;mu=t.mean(0);v=t-mu;c=v.T@v/len(t)
 tri=np.triu_indices(7,1);mv=np.r_[mu,np.diag(c)];cross=c[tri]@S
 rng=np.random.default_rng(seed);sh=np.column_stack([t[rng.permutation(len(t)),j] for j in range(7)])
 sm=sh.mean(0);sv=sh-sm;sc=sv.T@sv/len(t)
 err=max(float(np.max(abs(mu-sm))),float(np.max(abs(np.diag(c)-np.diag(sc)))))
 assert err<=1e-11,err
 return mv,cross,sc[tri]@S,err
def main():
 p=load(H/'protocol.json');pins=load(H/'source_pins.json')
 for n,w in pins.items():assert sha(H/n)==w,n
 cache=R/'ei_dsmil_patch_interface_20261108';expected=p['train_raw_cache_SHA256']
 for n,w in expected.items():
  f=cache/n;assert sha(f)==w,n;READ[str(f)]=w
 meta=arr(cache/'train_metadata.npz');assert len(meta['ids'])==610 and len(set(meta['ids']))==610
 local=arr(R/'ei_local_response_probe_20261106/train_local_response.npz')
 assert READ[str(R/'ei_local_response_probe_20261106/train_local_response.npz')]==p['old_local_SHA256']
 for k in ['ids','labels','counts','offsets','baseline_logits','route']:assert np.array_equal(meta[k],local[k]),k
 assert local['local_response'].shape==(610,28)
 raw={m:np.load(cache/f'train_{m}_patches.npy',mmap_mode='r') for m in ['CFP','OCT']}
 assert raw['CFP'].shape==(610,1024,768) and raw['OCT'].shape==(952,1024,768)
 assert all(a.dtype==np.float32 for a in raw.values())
 offsets=meta['offsets'];assert offsets[0]==0 and offsets[-1]==952 and np.array_equal(np.diff(offsets),meta['counts'])
 Q={m:np.linalg.qr(np.random.default_rng(j).standard_normal((768,7)),mode='reduced')[0] for j,m in enumerate(['CFP','OCT'])}
 S=np.linalg.qr(np.random.default_rng(2).standard_normal((21,14)),mode='reduced')[0]
 assert all(np.allclose(q.T@q,np.eye(7),atol=1e-14,rtol=0) for q in Q.values())
 # Synthetic: identical means/variances, opposite cross-channel relations.
 a=np.array([[1.,1.],[-1.,-1.]]);b=np.array([[1.,-1.],[-1.,1.]])
 assert np.array_equal(a.mean(0),b.mean(0)) and np.array_equal(a.var(0),b.var(0))
 assert not np.array_equal(a.T@a/2,b.T@b/2)
 save('started_summary.json',dict(pid=os.getpid(),unix=time.time(),train_only=True,model_forward=0))
 results={};errmax=0.
 for m,rawarr in raw.items():
  stats=[]
  for i in range(len(rawarr)):
   x=np.asarray(rawarr[i],dtype=np.float64);assert np.isfinite(x).all()
   seed=int.from_bytes(hashlib.sha256(f'20261110|{m}|{i}'.encode()).digest()[:8],'little')
   mv,cv,sh,err=descriptor(x,Q[m],S,seed);errmax=max(errmax,err);stats.append([mv,cv,sh])
   if (i+1)%100==0:print(json.dumps(dict(modality=m,images=i+1)),flush=True)
  results[m]=np.asarray(stats)
 image=dict(CFP=results['CFP'],OCT=results['OCT'],Q_CFP=Q['CFP'],Q_OCT=Q['OCT'],cross_sketch=S,offsets=offsets,ids=meta['ids'])
 perrecord=np.stack([results['OCT'][offsets[i]:offsets[i+1]].mean(0) for i in range(610)])
 rec={name:np.concatenate([results['CFP'][:,j],perrecord[:,j]],1).astype(np.float32) for j,name in enumerate(['MEANVAR','CROSS','SHUFFLED_CROSS'])}
 assert all(v.shape==(610,28) and np.isfinite(v).all() for v in rec.values())
 pack('per_image_statistics.npz',**image)
 pack('train_relation_descriptors.npz',ids=meta['ids'],labels=meta['labels'],baseline_logits=meta['baseline_logits'],counts=meta['counts'],OLD4=local['local_response'],**rec)
 assert all(sha(Path(n))==w for n,w in READ.items())
 save('completed_summary.json',dict(state='completed',records=610,CFP_images=610,OCT_images=952,patches_per_image=1024,
  projected_channels=7,features_per_arm=28,shuffle_marginal_max_abs=errmax,projection_fit_parameters=0,
  inputs=READ,outputs={n:sha(H/n) for n in ['per_image_statistics.npz','train_relation_descriptors.npz']},
  model_forward=0,backward=0,optimizer_updates=0,GPU_used=False,Test=False,new79_access=False,
  elapsed_seconds=time.monotonic()-START,unix=time.time(),keep_server_on=True))
 print('COMPLETED_CPU_CACHE_SUMMARY',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:save('failed_summary.json',dict(error=str(e),traceback=traceback.format_exc(),action='STOP_NO_RETRY'));raise
