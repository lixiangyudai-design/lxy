"""Read-only file audit after failure. No model imports or forward retry."""
from pathlib import Path
import json,hashlib,time,subprocess
import numpy as np
H=Path(__file__).resolve().parent;start=time.monotonic()
def read(n):return json.loads((H/n).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def save(n,x):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
failure=read('failed.json');ex=read('pipeline_exit.json');s=read('started.json');p=read('protocol.json')
assert ex['exit_code']==1 and failure['stage']=='isolated_DSMIL_CPU_forward'
assert not Path('/proc/'+str(s['pid'])).exists(),'Do not inspect while exporter still runs'
inputs=read('input_manifest.json');assert all(sha(k)==v for k,v in inputs.items())
assert all(sha(H/k)==v for k,v in read('payload_SHA256.json').items())
export_hashes={};summary={}
for split,n,k in [('val',79,134),('train',610,952)]:
 z=np.load(H/f'{split}_metadata.npz',allow_pickle=False)
 ref=np.load(p['reference_'+split],allow_pickle=False)
 for name in ref.files:assert np.array_equal(z[name],ref[name]),split+'/'+name
 assert len(z['ids'])==n and len(z['OCT_paths'])==k and int(z['offsets'][-1])==k
 assert np.array_equal(np.diff(z['offsets']),z['counts'])
 assert all(sorted(str(r).split(',')[1].split())==z['OCT_paths'][a:b].tolist() for r,a,b in zip(z['ids'],z['offsets'][:-1],z['offsets'][1:]))
 shapes={}
 for mod,count in [('CFP',n),('OCT',k)]:
  file=H/f'{split}_{mod}_patches.npy';x=np.load(file,mmap_mode='r')
  assert x.shape==(count,1024,768) and x.dtype==np.float32
  for i in range(0,count,8):assert np.isfinite(x[i:i+8]).all()
  shapes[mod]=dict(shape=list(x.shape),dtype=str(x.dtype),all_values_finite=True,bytes=file.stat().st_size)
  export_hashes[file.name]=sha(file)
 export_hashes[f'{split}_metadata.npz']=sha(H/f'{split}_metadata.npz')
 summary[split]=dict(records=n,OCT_views=k,all_baseline_arrays_exact=True,paths_and_offsets_verified=True,label_counts=np.bincount(z['labels'],minlength=4).tolist(),candidate_counts=sorted(set(z['counts'].tolist())),shapes=shapes)
save('export_SHA256.json',export_hashes)
r=dict(status='RAW_PATCH_FILES_VERIFIED_INTERFACE_FAILED',actual_process_exited=True,exit_code=1,scope='File hashes/headers/finite values and exact original baseline comparison only; no model forward retry',raw_patch_export=summary,all_original_source_and_checkpoint_hashes_unchanged=True,payload_unchanged=True,original_memory_state_receipt='NOT_SAVED before failure; original pre/post state equality assertions were passed before entering CPU stage according to executed source control flow',failure_stage=failure['stage'],failure_assertion='real CPU attention weight sum error <=1e-6',exact_failure_error='UNKNOWN_NOT_SAVED',exact_failure_case='UNKNOWN_NOT_SAVED',synthetic_checks='Reached real loop after all synthetic assertions, according to source control flow; detailed per-test list not saved',real_interface_result='FAILED_PRESET_CHECK; full completion not claimed',new_forward_calls=0,training_updates=0,classification_metrics=0,elapsed_seconds=time.monotonic()-start,GPU_processes_now=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),server_kept_on=True,next='STOP_WAIT_USER; no retry, threshold relaxation or training')
save('file_audit_after_failure.json',r)
print(json.dumps(r))
