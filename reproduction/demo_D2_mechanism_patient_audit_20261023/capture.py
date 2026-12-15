"""Read-only frozen replay of D0 and D2; no optimizer or backward."""
from pathlib import Path
import sys,json,hashlib,os,tarfile
from datetime import datetime
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1];OLD=ROOT/'reproduction/demo_gate_readout_adaptation_20261022'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OLD))
from adaptation import Adaptation,ALLOWED
from reproduction.shared_gate_control_20261019 import tensor_hash
READS={}
def sha(p):
 p=Path(p);h=hashlib.sha256(p.read_bytes()).hexdigest();READS[str(p)]=h;return h
def js(p):sha(p);return json.loads(Path(p).read_text())
def npz(p):sha(p);return np.load(p,allow_pickle=False)
def pt(p):sha(p);return torch.load(p,map_location='cpu',weights_only=True)
def save(n,x):
 with (P/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
torch.set_num_threads(4)
sha(__file__)
for f in ['adaptation.py','experiment.py','protocol.json','D2_config.json','formal_launch_review.json','融合门控与分类读出适配_受控实验审计报告.md']:
 sha(OLD/f)
for f in ['demo_bimodal_interface_20261021/bimodal_demo.py','demo_metric_audit_20261022/single_label_metrics.py']:
 sha(ROOT/'reproduction'/f)
originalfile=ROOT/'reproduction/demo_paired_screen_20261022/run/demo/best_head.pt'
assert sha(originalfile)=='fba0351d5bde4084e15090ba0804192afbf936c773f521d7ba53d036c58bed8b'
original=pt(originalfile)['state_dict'];d2file=OLD/'run/D2/best_mAP.pt';d2=pt(d2file)
done=js(OLD/'run/completed.json');assert d2['iteration']==735 and d2['arm']=='D2'
assert sha(d2file)==done['arms']['D2']['checkpoints']['best_mAP.pt']
assert tensor_hash(d2['state_dict'].items())==js(OLD/'run/D2/validation_step0735.json')['state_sha256']
changed=[]
for n,t in original.items():
 if not torch.equal(t,d2['state_dict'][n]):changed.append(n)
assert set(changed)==set(ALLOWED['D2'])
# Check current original EI and all provenance that was used to build the caches.
manifest=js(OLD/'audit/source_manifest.json');assert all(sha(f)==h for f,h in manifest.items())
cachehash=js(OLD/'prepare/cache_manifest.json');assert all(sha(f)==h for f,h in cachehash.items())
a=npz(OLD/'prepare/val_intermediates.npz');out={'ids':a['ids'],'labels':a['labels'],'experts':a['experts'],'groups':a['groups']}
replay={}
for name,state,ref in [('D0',original,OLD/'run/D0/validation_step0000.npz'),('D2',d2['state_dict'],OLD/'run/D2/validation_step0735.npz')]:
 expected=npz(ref);model=Adaptation(original,'D0').cuda().eval().requires_grad_(False);model.demo.load_state_dict(state,strict=True)
 before=tensor_hash(model.demo.state_dict().items());col={k:[] for k in ['scores','gates','fused','neck']};buf={}
 hook=model.demo.bottleneck.register_forward_hook(lambda m,x,y:buf.__setitem__('neck',y.detach().clone()))
 try:
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
   for i in range(0,79,8):
    z,g,f=model(torch.from_numpy(a['groups'][i:i+8].copy()).cuda().bfloat16(),torch.from_numpy(a['experts'][i:i+8].copy()).cuda().bfloat16())
    for k,v in {'scores':z,'gates':g,'fused':f,'neck':buf['neck']}.items():col[k].append(v.float().cpu().numpy())
 finally:hook.remove()
 for k,vs in col.items():out[name+'_'+k]=np.concatenate(vs)
 assert np.array_equal(out[name+'_scores'],expected['scores']) and np.array_equal(out[name+'_gates'],expected['gates'])
 assert tensor_hash(model.demo.state_dict().items())==before and all(p.grad is None for p in model.parameters())
 assert np.array_equal(expected['ids'],a['ids']) and np.array_equal(expected['labels'],a['labels'])
 neck=torch.from_numpy(out[name+'_neck']).bfloat16().float().numpy().astype(float).reshape(79,3,64)
 weight=model.demo.classifier.weight.detach().bfloat16().float().cpu().numpy().astype(float)
 contrib=np.stack([neck[:,j]@weight[:,j*64:(j+1)*64].T for j in range(3)],1)
 out[name+'_contributions']=contrib
 error=float(np.abs(contrib.sum(1)-out[name+'_scores']).max());assert error<np.abs(contrib.sum(1)).max()/128+.001
 replay[name]={'logits_exact':True,'gates_exact':True,'weights_buffers_unchanged':True,'prediction_changes_from_saved':0,'contribution_sum_vs_BF16_scores_max_error':error}
base=npz(ROOT/'reproduction/demo_paired_screen_20261022/prepare/baseline_validation.npz');assert np.array_equal(base['ids'],a['ids']);out['EI_scores']=base['scores']
np.savez_compressed(P/'captured.npz',**out)
# List only metadata candidates outside raw ImageData; do not descend into it or Test.
search={}
for folder in [ROOT,ROOT/'data',ROOT.parent/'data',ROOT/'datasplit/mmc-amd_train_balance',ROOT/'datasplit/mmc-amd_val']:
 search[str(folder)]=[x.name for x in folder.iterdir() if x.is_file() and 'test' not in x.name.lower() and x.suffix.lower() in ['.md','.json','.csv','.tsv','.txt','.xlsx','.pdf']]
meta=pt(ROOT/'reproduction/demo_paired_screen_20261022/cache/metadata.pt')
save('server_metadata_inventory.json',{'candidate_filenames_only':search,'cache_metadata_fields':{s:list(meta[s]) for s in ['train','val']},'patient_ID_or_dates_in_cache':False,'raw_ImageData_not_enumerated':True,'no_Test':True})
save('capture_receipt.json',{'state':'passed','time':datetime.now().astimezone().isoformat(),'replay':replay,'changed_D2_tensors':changed,'D2_checkpoint_SHA256':sha(d2file),'captured_sha256':sha(P/'captured.npz'),'no_training':True,'no_backward':True,'no_Test':True,'server_verified_current':True})
save('server_inputs_read.json',READS);os.sync()
with tarfile.open(P/'capture_export.tar.gz','x:gz') as t:
 for f in [P/'captured.npz',P/'capture_receipt.json',P/'server_inputs_read.json',P/'server_metadata_inventory.json']:t.add(f,arcname=f.name)
print(json.dumps({'sha256':hashlib.sha256((P/'capture_export.tar.gz').read_bytes()).hexdigest(),'bytes':(P/'capture_export.tar.gz').stat().st_size}))
