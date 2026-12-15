"""Local read-only source/checkpoint/split audit; remote-current checks remain explicit."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
import csv,hashlib,json,re,sys
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.demo_bimodal_interface_20261021.bimodal_demo import BimodalDeMo
from reproduction.shared_gate_control_20261019 import tensor_hash
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(name,x):
    with (P/name).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
names=['demo_bimodal_interface_20261021','demo_residual_bimodal_20261022','demo_group_diagnostic_20261022',
       'demo_class_conditioned_fusion_20261022','demo_metric_audit_20261022']
inventory={}
for name in names:
    folder=ROOT/'reproduction'/name
    inventory[name]={str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in folder.rglob('*')
        if f.is_file() and f.suffix in ['.py','.json','.jsonl','.log','.exit','.md','.pt'] and '__pycache__' not in f.parts}
mapping=read(ROOT/'datasplit/mapping_mmc-amd.json');assert mapping=={'no_amd':0,'dry_amd':1,'pcv':2,'wet_amd':3}
old=ROOT/'reproduction/demo_paired_screen_20261022/verified_download'
meta=torch.load(old/'cache/metadata.pt',map_location='cpu',weights_only=True)
splits={};rows_by_split={}
for split,folder in [('train','mmc-amd_train_balance'),('val','mmc-amd_val')]:
    path=ROOT/'datasplit'/folder/'anno.txt';rows=[s.split('\t') for s in path.read_text(encoding='utf8').splitlines() if s]
    unique={}
    for row in rows:
        assert len(row)==2 and row[1] in mapping
        assert row[0] not in unique or unique[row[0]]==row
        unique[row[0]]=row
    assert set(unique)==set(meta[split]['ids'])
    assert all(mapping[unique[id_][1]]==int(y) for id_,y in zip(meta[split]['ids'],meta[split]['labels']))
    counts=Counter(row[1] for row in rows);unique_counts=Counter(row[1] for row in unique.values());multiplicity=Counter(row[0] for row in rows)
    splits[split]={'annotation_sha256':sha(path),'rows':len(rows),'unique_records':len(unique),'class_rows':dict(counts),
        'class_unique_records':dict(unique_counts),'overall_extra_repeat_fraction':(len(rows)-len(unique))/len(rows),
        'class_sampling_multipliers':{c:counts[c]/unique_counts[c] for c in mapping},
        'class_extra_repeat_fraction':{c:1-unique_counts[c]/counts[c] for c in mapping},
        'record_multiplicity_histogram':dict(Counter(multiplicity.values())),'IDs_labels_match_cached_metadata':True}
    rows_by_split[split]=unique
train=set(rows_by_split['train']);val=set(rows_by_split['val']);assert not train&val
individual=[]
for i in [0,1]:
    overlap={x.split(',')[i] for x in train}&{x.split(',')[i] for x in val}
    assert not overlap;individual.append(len(overlap))
def filename_proxy(id_):
    stem=Path(id_.split(',')[0]).stem
    stem=re.sub(r'^f-[a-z]-','',stem,flags=re.I)
    return re.sub(r'-(?:l|r)$','',stem,flags=re.I)
proxy={}
for split,ids in [('train',train),('val',val)]:
    index=defaultdict(list)
    for s in sorted(ids):index[filename_proxy(s)].append(s)
    proxy[split]=index
overlap=sorted(set(proxy['train'])&set(proxy['val']))
possible=[{'filename_subject_proxy':key,'train_records':proxy['train'][key],'val_records':proxy['val'][key],
           'confirmed_patient_identity':False} for key in overlap]
save('possible_cross_split_subjects.json',possible)
headfile=old/'run/demo/best_head.pt';assert sha(headfile)=='fba0351d5bde4084e15090ba0804192afbf936c773f521d7ba53d036c58bed8b'
ck=torch.load(headfile,map_location='cpu',weights_only=True);assert ck['iteration']==441 and ck['arm']=='demo'
model=BimodalDeMo().eval();model.load_state_dict(ck['state_dict'],strict=True)
assert tensor_hash(model.state_dict().items())=='5762629ea241248d6d1a05450be95ec7bf4e4643a89cb409519729ef1d02a7c0'
d1=['bottleneck.weight','classifier.weight'];d2=['reduce.0.weight','reduce.0.bias','gate_q.weight','gate_k.weight']
params=dict(model.named_parameters());allowed={'D0':[],'D1':d1,'D2':d2,'D3':d1+d2}
arm_parameters={a:{'names':ns,'count':sum(params[n].numel() for n in ns),
                   'shapes':{n:list(params[n].shape) for n in ns}} for a,ns in allowed.items()}
assert [arm_parameters[a]['count'] for a in allowed]==[0,960,20544,21504]
sources={str(ROOT/'reproduction/demo_bimodal_interface_20261021/bimodal_demo.py'):'5e8df3be2b9aa05151f6052d680ff8f5b09e6d7632166b7b669e80a0b5a8c71c',
         str(ROOT/'reproduction/demo_metric_audit_20261022/single_label_metrics.py'):'8a6baefa2336f7f9cdc4b78c1660c428c7ebc598ae289d5882de61ca415fad37'}
assert all(sha(Path(f))==h for f,h in sources.items())
diag=np.load(ROOT/'reproduction/demo_group_diagnostic_20261022/verified_download/diagnostic_arrays.npz',allow_pickle=False)
orig=np.load(old/'run/demo/validation_step0441.npz',allow_pickle=False)
assert np.array_equal(diag['scores'],orig['scores']) and diag['groups'].shape==diag['experts'].shape==(79,3,64)
assert np.array_equal(diag['weighted'],diag['experts']*diag['gates'][:,:,None])
cache_manifest=read(old/'prepare/cache_manifest.json')
hist_gradient=[]
for f in [ROOT/'reproduction/demo_class_conditioned_fusion_20261022/verified_download/run/training.jsonl',
          ROOT/'reproduction/demo_residual_bimodal_20261022/verified_download/run/training.jsonl']:
    lines=[json.loads(s) for s in f.read_text().splitlines()];hist_gradient.append({'file':str(f.relative_to(ROOT)),
        'sha256':sha(f),'updates':len(lines),'first_lr':lines[0]['lr'],'maximum_lr':max(x['lr'] for x in lines),'final_lr':lines[-1]['lr'],
        'first_gradient_norms_if_recorded':lines[0].get('gate_gradient_norms')})
receipt={'state':'local_audit_passed_remote_current_checks_pending','time':datetime.now().astimezone().isoformat(),
    'source_inventory':inventory,'DeMo441_checkpoint_file_sha256':sha(headfile),'DeMo441_state_sha256':tensor_hash(model.state_dict().items()),
    'EI_MSRA_checkpoint_sha256_historical':'7f5acc62ba2a152b600c1a0c3513d041ba98f77b0b4fe9aeb515c9586ab38dc5',
    'EI_checkpoint_current_server_rehash_pending':True,'original_classifier_already_trained':True,
    'call_graph':'hdm CFP/OCT/Joint[B,64] -> reduce[0:Linear192to64,1:QuickGELU,2:BN64] -> gate_q/gate_k -> attention softmax[B,1,3] -> multiply expert outputs[B,3,64] -> concat192 -> BN192 -> biasfreeLinear192to4',
    'arms':arm_parameters,'data':splits,'paired_ID_overlap':0,'single_modality_path_overlap':individual,
    'patient_audit':{'verified_patient_ID_available':False,'filename_proxy_rule':'Remove modality/class prefix f-?- and eye-side suffix -l/-r only; preserve cohort prefixes.',
        'possible_cross_split_subject_proxy_count':len(possible),'patient_independence_confirmed':False,
        'repeated_visit_independence_confirmed':False,'interpretation':'Filename proxy overlaps are possible cross-eye/subject relationships, not verified patient identifiers. Image disjointness does not establish patient independence.'},
    'intermediate_val_available_locally':True,'train_intermediates_require_frozen_forward_on_existing_server_token_cache':True,
    'historic_token_cache_manifest':cache_manifest,'prior_training_protocol_evidence':hist_gradient,
    'server_connection':'Previous bridge inactive;40877TCP5second timeout. No server current-state conclusion.',
    'training_authorized_only_after':'Current server hash/split audit AND all79 cached pre-gate reconstruction/arm initialization/smoke checks pass.',
    'no_training_started':True,'no_Test_accessed':True,'main_agent_serial':True}
save('stage1_local_audit.json',receipt)
rows=[]
for c in mapping:
    st=splits['train'];rows.append({'class':c,'unique_records':st['class_unique_records'][c],'balanced_rows':st['class_rows'][c],
        'sampling_multiplier':st['class_sampling_multipliers'][c],'extra_repeat_fraction':st['class_extra_repeat_fraction'][c]})
with (P/'class_sampling_audit.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps({'state':receipt['state'],'arms':arm_parameters,'data':splits,'patient_audit':receipt['patient_audit']},ensure_ascii=False,indent=2))
