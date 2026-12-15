"""Independent CPU-only file verification, after the frozen exporter has exited."""
from pathlib import Path
import json,hashlib,subprocess,time
import numpy as np
H=Path(__file__).resolve().parent;start=time.monotonic()
def read(n):return json.loads((H/n).read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
assert not (H/'failed.json').exists()
c=read('completed.json');ex=read('pipeline_exit.json');s=read('started.json');f=read('frozen_state.json');t=read('interface_probe.json')
assert c['state']=='completed' and ex['exit_code']==0
assert not Path('/proc/'+str(s['pid'])).exists(),'Exporter not exited'
assert f['before']==f['after']=='277f569862b5e079fd1a30dd8a56e43e0881f03149339fd3ce5fadc780e6f8dc'
assert t['candidate_parameters']==130312 and t['status']=='FORWARD_INTERFACE_PASS_ONLY'
assert not t['candidate_in_final_prediction'] and t['gradient_test']=='NOT_RUN' and t['candidate_training']=='NOT_RUN'
assert c['parameter_updates']==c['backward_calls']==c['optimizer_instances']==c['classification_metrics']==0
assert all(sha(p)==v for p,v in c['inputs'].items())
assert all(sha(H/p)==v for p,v in c['export_SHA256'].items())
shapes={}
for split,n,k in [('train',610,952),('val',79,134)]:
 z=np.load(H/f'{split}_metadata.npz',allow_pickle=False)
 assert len(z['ids'])==n and len(z['OCT_paths'])==k
 assert np.array_equal(np.diff(z['offsets']),z['counts']) and int(z['offsets'][-1])==k
 for mod,count in [('CFP',n),('OCT',k)]:
  x=np.load(H/f'{split}_{mod}_patches.npy',mmap_mode='r')
  assert x.shape==(count,1024,768) and x.dtype==np.float32
  # All values were checked during export; independent check every saved chunk.
  for i in range(0,count,8):assert np.isfinite(x[i:i+8]).all()
  shapes[f'{split}_{mod}']=dict(shape=list(x.shape),dtype=str(x.dtype),all_values_finite=True)
 real=[x for x in t['tests'] if x['kind']=='real_patch' and x['split']==split]
 assert set(x['candidate_count'] for x in real)==set(z['counts'].tolist())
 assert all(x['repeat_exact'] and x['finite'] and x['attention_sum_error']<=1e-6 for x in real)
r=dict(status='INDEPENDENT_FILE_CHECK_PASS',elapsed_seconds=time.monotonic()-start,exporter_exited=True,exit_code=0,all_original_input_hashes_unchanged=True,all_export_hashes_match=True,all_saved_patches_finite=True,original_state_unchanged=True,shapes=shapes,synthetic_cases=sum(x['kind']=='synthetic' for x in t['tests']),real_cases=sum(x['kind']=='real_patch' for x in t['tests']),candidate_forward_only=True,training='NOT_RUN',GPU_processes_now=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip(),server_kept_on=True)
with (H/'independent_remote_verification.json').open('x',encoding='utf-8') as out:json.dump(r,out,ensure_ascii=False,indent=2)
print(json.dumps(r))
