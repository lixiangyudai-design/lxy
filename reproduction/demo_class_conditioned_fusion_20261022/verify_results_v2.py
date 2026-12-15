"""Independent CPU audit, canonical metrics, paired case tables; no model training."""
import argparse,csv,hashlib,json,math,sys,tarfile
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1];D=P/'verified_download'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P))
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
from reproduction.shared_gate_control_20261019 import tensor_hash
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,x):
    with (P/name).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def writecsv(name,rows):
    with (P/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prob(z):
    z=z.astype(float);e=np.exp(z-z.max(1,keepdims=True));return e/e.sum(1,keepdims=True)

ap=argparse.ArgumentParser();ap.add_argument('--archive-sha256',required=True);args=ap.parse_args()
assert sha(P/'results_small.tar.gz')==args.archive_sha256
with tarfile.open(P/'results_small.tar.gz','r:gz') as tar:
    for member in tar.getmembers():
        target=(D/member.name).resolve();assert member.isfile() and target.is_relative_to(D.resolve())
        data=tar.extractfile(member).read();target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert target.read_bytes()==data
        else:
            with target.open('xb') as f:f.write(data)
manifest=read(D/'results_manifest.json')
assert all(sha(D/name)==h for name,h in manifest.items())
cfg=read(P/'config.json');done=read(D/'run/completed.json');pre=read(D/'prepare/passed.json');server=read(D/'server_verification.json')
assert done['state']=='completed' and done['iterations']==1470 and done['seed']==0
assert (D/'run.exit').read_text().strip()=='0' and not (D/'run/failed.json').exists()
assert server['state']=='passed' and server['actual_python_exited']
for key in ['gate_parameters_changed','frozen_readout_unchanged','frozen_demo_unchanged','source_inputs_unchanged','cache_unchanged','no_Test','server_kept_on']:
    assert done[key] is True
old=ROOT/'reproduction/demo_paired_screen_20261022/verified_download'
meta=torch.load(old/'cache/metadata.pt',map_location='cpu',weights_only=True)
assert len(meta['train']['ids'])==610 and len(meta['val']['ids'])==79
assert not set(meta['train']['ids'])&set(meta['val']['ids'])
original=np.load(old/'run/demo/validation_step0441.npz',allow_pickle=False)
base=np.load(old/'prepare/baseline_validation.npz',allow_pickle=False)
assert np.array_equal(base['ids'],original['ids']) and np.array_equal(base['labels'],original['labels'])
y=original['labels'];op=original['scores'].argmax(1);bp=base['scores'].argmax(1);focus=np.isin(y,[1,2])&(op==3)
assert [(focus&(y==c)).sum() for c in [1,2]]==[8,10]
def accept(m):
    q=cfg['acceptance'];rr=m['recall']
    return bool(round(m['accuracy']*79)>=69 and m['mS2']>=q['minimum_mS2'] and rr[0]>=q['minimum_no_amd_recall'] and rr[1]>=.8 and rr[2]>=.8 and rr[3]>=q['minimum_wet_recall'])
rows=[];cases=[];perclass=[];matrices={};metric_objects={};gates={};val_loss={}
for step in cfg['validation_steps']:
    a=np.load(D/f'run/validation_step{step:04d}.npz',allow_pickle=False);row=read(D/f'run/validation_step{step:04d}.json')
    for k in ['ids','labels']:assert np.array_equal(a[k],original[k])
    z=a['scores'];weights=a['weights'];assert z.shape==(79,4) and weights.shape==(79,4,3)
    assert np.isfinite(z).all() and np.isfinite(weights).all() and weights.min()>=0 and weights.max()<=3
    assert np.allclose(weights.sum(2),3,atol=1e-6,rtol=0)
    if step==0:
        assert np.array_equal(z,original['scores']) and np.array_equal(weights,np.ones_like(weights))
    result=evaluate(z,y)['metrics']['softmax'];pred=z.argmax(1);probability=prob(z)
    for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']:
        assert abs(result[k]-row['metrics'][k])<1e-14
    assert result['confusion_matrix']==row['metrics']['confusion_matrix'] and row['development_rules_passed']==accept(result)
    ce=float(torch.nn.functional.cross_entropy(torch.from_numpy(z),torch.from_numpy(y)))
    assert abs(ce-row['validation_CE'])<1e-6
    facts={'correct':int((pred==y).sum()),'corrected_vs_DeMo':int(((op!=y)&(pred==y)).sum()),
        'new_errors_vs_DeMo':int(((op==y)&(pred!=y)).sum()),'corrected_vs_EI':int(((bp!=y)&(pred==y)).sum()),
        'new_errors_vs_EI':int(((bp==y)&(pred!=y)).sum()),'dry_to_wet':int(((y==1)&(pred==3)).sum()),
        'PCV_to_wet':int(((y==2)&(pred==3)).sum()),'focus18_corrected':int((focus&(pred==y)).sum()),
        'label_changes_vs_DeMo':int((pred!=op).sum()),'probability_only_changes_vs_DeMo':int(((pred==op)&(np.abs(probability-prob(original['scores'])).max(1)>1e-7)).sum())}
    assert facts['correct']-58==facts['corrected_vs_DeMo']-facts['new_errors_vs_DeMo']
    rr={'iteration':step,**{k:result[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
        'validation_CE':ce,'development_rules_passed':accept(result),**facts}
    rows.append(rr);matrices[str(step)]=result['confusion_matrix'];metric_objects[str(step)]=result;val_loss[str(step)]=ce
    gates[str(step)]={'mean_by_class_group':weights.mean(0).tolist(),'sample_SD_by_class_group':weights.std(0,ddof=1).tolist(),
        'min':float(weights.min()),'max':float(weights.max())}
    for c,name in enumerate(CLASS_NAMES):
        perclass.append({'iteration':step,'class':name,'AP':result['class_AP'][c],'AUC':result['class_AUC'][c],
            'Precision':result['class_precision'][c],'Recall':result['recall'][c],'F1':result['class_F1'][c]})
    for i,id_ in enumerate(a['ids']):
        cases.append({'iteration':step,'ID':str(id_),'true':CLASS_NAMES[int(y[i])],'original_DeMo_pred':CLASS_NAMES[int(op[i])],
            'EI_pred':CLASS_NAMES[int(bp[i])],'pred':CLASS_NAMES[int(pred[i])],'known18':bool(focus[i]),
            **{'prob_'+c:float(probability[i,j]) for j,c in enumerate(CLASS_NAMES)},
            'corrected_vs_DeMo':bool(op[i]!=y[i] and pred[i]==y[i]),'new_error_vs_DeMo':bool(op[i]==y[i] and pred[i]!=y[i]),
            'corrected_vs_EI':bool(bp[i]!=y[i] and pred[i]==y[i]),'new_error_vs_EI':bool(bp[i]==y[i] and pred[i]!=y[i]),
            **{'weight_'+c+'_'+g:float(weights[i,j,k]) for j,c in enumerate(CLASS_NAMES) for k,g in enumerate(['cfp','oct','joint'])}})
best=max(rows,key=lambda x:x['mAP']);eligible=[r for r in rows if r['development_rules_passed']]
assert best['iteration']==done['best_mAP']['iteration']
candidate=max(eligible,key=lambda x:x['mAP']) if eligible else None
assert (candidate is not None)==done['candidate_exists']
if candidate:assert candidate['iteration']==done['best_candidate']['iteration']
history=[json.loads(s) for s in (D/'run/training.jsonl').read_text().splitlines()];assert len(history)==1470
rng=torch.Generator().manual_seed(0);balanced=meta['balanced_index'];perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0
for i,row in enumerate(history,1):
    if cursor>=len(perm):perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0
    ix=perm[cursor:cursor+8];cursor+=8
    assert row['iteration']==i and row['indices']==ix.tolist() and row['labels']==meta['train']['labels'][ix].tolist()
    assert all(0<=j<610 for j in row['indices']) and math.isfinite(row['train_CE'])
    lr=.01*i/147 if i<=147 else 1e-6+(.01-1e-6)*.5*(1+math.cos(math.pi*(i-147)/(1470-147)))
    assert abs(row['lr']-lr)<=4*np.finfo(np.float64).eps*.01 and all(math.isfinite(g) for g in row['gate_gradient_norms'].values())
ck=torch.load(old/'run/demo/best_head.pt',map_location='cpu',weights_only=True)['state_dict']
initial=torch.load(D/'initial_readout.pt',map_location='cpu',weights_only=True)['state_dict'];checkpoint_checks={}
for name,h in done['checkpoints'].items():
    path=D/'run'/name;assert sha(path)==h
    value=torch.load(path,map_location='cpu',weights_only=True);s=value['state_dict']
    assert all(torch.isfinite(t).all() for t in s.values() if t.is_floating_point())
    for k,t in s.items():
        if k.startswith('frozen_bn.'):assert torch.equal(t,ck['bottleneck.'+k.split('.',1)[1]])
        elif k.startswith('frozen_classifier.'):assert torch.equal(t,ck['classifier.'+k.split('.',1)[1]])
        else:assert k.startswith('gate.')
    assert sum(t.numel() for k,t in s.items() if k.startswith('gate.'))==6572
    if name=='best_mAP.pt':
        assert value['iteration']==best['iteration'] and tensor_hash(s.items())==done['best_mAP']['readout_state_sha256']
    if name=='best_candidate.pt':
        assert candidate and value['iteration']==candidate['iteration'] and tensor_hash(s.items())==done['best_candidate']['readout_state_sha256']
    checkpoint_checks[name]={'sha256':h,'iteration':value['iteration'],'frozen_readout_exactly_matches_original_DeMo':True}
loss={'first147_train_CE_mean':float(np.mean([x['train_CE'] for x in history[:147]])),
      'last147_train_CE_mean':float(np.mean([x['train_CE'] for x in history[-147:]])),
      'validation_CE_by_step':val_loss}
controls={name:evaluate(z,y)['metrics']['softmax'] for name,z in [('EI_MSRA',base['scores']),('independent_DeMo441',original['scores'])]}
result={'state':'verified','time':datetime.now().astimezone().isoformat(),'best_mAP':best,'candidate':candidate,
    'all_passing_steps':[x['iteration'] for x in eligible],'final':rows[-1],'controls':controls,'all_step_metrics':metric_objects,
    'gates':gates,'loss_behavior':loss,'checkpoints':checkpoint_checks,
    'verification':{'all11_probabilistic_metrics_recomputed':True,'all869_case_rows':len(cases)==869,
        'all1470_training_indices_labels_schedule_verified':True,'all79_initial_logits_exact':True,
        'historical_BN_classifier_equal_in_every_checkpoint':True,'server_source_cache_hash_receipt_passed':True,
        'no_Test':True,'no_extra_training':True,'server_kept_on':True}}
save('independent_verification.json',result);save('confusion_matrices.json',matrices);save('class_gate_statistics.json',gates)
writecsv('validation_metrics.csv',rows);writecsv('per_class_metrics.csv',perclass);writecsv('per_sample_changes.csv',cases)
writecsv('known18_all_steps.csv',[x for x in cases if x['known18']])
writecsv('training_loss.csv',[{'iteration':x['iteration'],'lr':x['lr'],'train_CE':x['train_CE']} for x in history])
print(json.dumps({'state':'verified','best_mAP':best,'candidate':candidate,'final':rows[-1],'loss':loss},ensure_ascii=False,indent=2))
