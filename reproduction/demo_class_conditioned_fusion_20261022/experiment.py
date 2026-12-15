"""One fixed gate-only experiment. All historical files are read-only inputs."""
import argparse,hashlib,json,math,os,sys,traceback
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(P))
from class_conditioned_gate import ClassConditionedReadout
from reproduction.demo_bimodal_interface_20261021.bimodal_demo import BimodalDeMo
from reproduction.demo_metric_audit_20261022.single_label_metrics import evaluate,CLASS_NAMES
from reproduction.shared_gate_control_20261019 import tensor_hash
from reproduction.branch_diagnostic_20261019 import read,save,sha,now
OWNED=None

def gpu_jobs():
    import subprocess
    return subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip().split()

def context():
    torch.set_num_threads(4);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    assert not [x for x in gpu_jobs() if int(x)!=os.getpid()], 'Other GPU computation exists'
    assert torch.cuda.is_bf16_supported() and os.environ.get('EI_USE_SDPA')=='1'
    cfg=read(P/'config.json');old=ROOT/cfg['feature_source']
    assert list(CLASS_NAMES)==cfg['class_order']
    assert sha(ROOT/cfg['head_checkpoint'])==cfg['head_checkpoint_sha256']
    assert read(P/'cpu_checks_passed.json')['state']=='passed'
    sources=read(old/'prepare/source_manifest.json')
    sources.update(read(old/'prepare/image_manifest.json'));sources.update(read(old/'prepare/cache_manifest.json'))
    diag=read(ROOT/'reproduction/demo_group_diagnostic_20261022/attempt2/protocol.json')
    sources.update({str(ROOT/k):v for k,v in diag['source_SHA256'].items()})
    for f in ['config.json','class_conditioned_gate.py','experiment.py','launch.py','cpu_checks.py','cpu_checks_passed.json','implementation_review.json']:
        sources[str(P/f)]=sha(P/f)
    assert all(sha(f)==h for f,h in sources.items()),'Historical source/cache/image changed'
    meta=torch.load(old/'cache/metadata.pt',map_location='cpu',weights_only=True)
    assert len(meta['train']['ids'])==610 and len(set(meta['train']['ids']))==610
    assert len(meta['val']['ids'])==79 and len(set(meta['val']['ids']))==79
    assert not set(meta['train']['ids'])&set(meta['val']['ids'])
    for which in range(2):
        assert not {s.split(',')[which] for s in meta['train']['ids']}&{s.split(',')[which] for s in meta['val']['ids']}
    assert torch.bincount(meta['train']['labels'][meta['balanced_index']],minlength=4).tolist()==[292]*4
    assert len(meta['balanced_index'])==1168
    # Positive allowlist: only the two originally audited train/val token caches.
    mm={s:np.load(old/f'cache/{s}_tokens.npy',mmap_mode='r',allow_pickle=False) for s in ['train','val']}
    assert mm['train'].shape==(610,2,1025,768) and mm['val'].shape==(79,2,1025,768)
    ck=torch.load(ROOT/cfg['head_checkpoint'],map_location='cpu',weights_only=True)
    assert ck['iteration']==441 and ck['arm']=='demo'
    demo=BimodalDeMo().requires_grad_(False).eval();demo.load_state_dict(ck['state_dict'],strict=True)
    assert demo.heads==1 and demo.dim==64 and tensor_hash(demo.state_dict().items())==cfg['head_state_sha256']
    model=ClassConditionedReadout(demo)
    assert {n for n,p in model.named_parameters() if p.requires_grad}=={'gate.net.0.weight','gate.net.0.bias','gate.net.2.weight','gate.net.2.bias'}
    return cfg,old,sources,meta,mm,demo,model

def readonly_hash(model):return tensor_hash([(n,t) for n,t in model.state_dict().items() if not n.startswith('gate.')])
def state(model):return {n:t.detach().cpu().clone() for n,t in model.state_dict().items()}
def fused_batch(f,ix):return torch.from_numpy(np.array(f[ix],copy=True)).cuda()
def probabilities(x):
    x=x.astype(float);e=np.exp(x-x.max(1,keepdims=True));return e/e.sum(1,keepdims=True)

def predict(model,fused):
    before=readonly_hash(model);model.eval();scores=[];weights=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(fused),8):
            z,w=model(fused_batch(fused,slice(i,i+8)),True)
            scores.append(z.float().cpu().numpy());weights.append(w.cpu().numpy())
    assert readonly_hash(model)==before and not model.frozen_bn.training
    model.train();return np.concatenate(scores),np.concatenate(weights)

def prepare():
    global OWNED
    OWNED=P/'prepare';OWNED.mkdir();save(OWNED/'started.json',{'time':now(),'pid':os.getpid(),'phase':'prepare'})
    cfg,old,sources,meta,mm,demo,model=context();save(OWNED/'source_manifest.json',sources)
    demo.cuda().eval();before=tensor_hash(demo.state_dict().items());cache=P/'cache';cache.mkdir()
    caches={};raw={};fused={}
    historical=np.load(old/'run/demo/validation_step0441.npz',allow_pickle=False)
    diagnostic=np.load(ROOT/'reproduction/demo_group_diagnostic_20261022/attempt2/diagnostic_arrays.npz',allow_pickle=False)
    # DeMo itself stays eval even for train-cache extraction; no updates or dropout.
    for split in ['train','val']:
        fs=[];ss=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,len(mm[split]),8):
                arr=np.array(mm[split][i:i+8],copy=True)
                assert all(hashlib.sha256(row.tobytes()).hexdigest()==meta[split]['row_sha256'][i+j] for j,row in enumerate(arr))
                x=torch.from_numpy(arr).cuda()
                z,details=demo(x[:,0,1:],x[:,1,1:],x[:,0,0],x[:,1,0],True)
                assert details['features'].shape==(len(x),192) and details['features'].dtype==torch.float32
                assert details['gates'].shape==(len(x),1,3)
                fs.append(details['features'].cpu().numpy());ss.append(z.float().cpu().numpy())
        f=np.concatenate(fs);z=np.concatenate(ss);assert f.shape==(len(meta[split]['ids']),192)
        assert np.isfinite(f).all() and np.isfinite(z).all()
        if split=='val':
            assert np.array_equal(z,historical['scores'])
            assert meta[split]['ids']==historical['ids'].tolist() and np.array_equal(meta[split]['labels'].numpy(),historical['labels'])
            assert np.array_equal(f,diagnostic['weighted'].reshape(79,192))
        fn=cache/f'{split}_fused.npy';np.save(fn,f);caches[str(fn)]=sha(fn);fused[split]=f;raw[split]=z
        np.savez_compressed(OWNED/f'original_{split}.npz',ids=np.array(meta[split]['ids']),labels=meta[split]['labels'].numpy(),scores=z)
        print(json.dumps({'phase':'fused_cache','split':split,'n':len(f),'time':now()}),flush=True)
    assert tensor_hash(demo.state_dict().items())==before and all(p.grad is None for p in demo.parameters())
    save(OWNED/'cache_manifest.json',caches)
    model.cuda().train();rh=readonly_hash(model);initial=state(model)
    z,w=predict(model,fused['val'])
    assert np.array_equal(z,historical['scores']),'Initialization logits must be exactly equal'
    assert np.array_equal(z.argmax(1),historical['scores'].argmax(1))
    assert np.array_equal(w,np.ones_like(w))
    pd=float(np.abs(probabilities(z)-probabilities(historical['scores'])).max());assert pd==0
    np.savez_compressed(OWNED/'initialization_validation.npz',ids=historical['ids'],labels=historical['labels'],scores=z,weights=w)
    ix=[i for c in range(4) for i in np.flatnonzero(meta['train']['labels'].numpy()==c)[:2]]
    f=fused_batch(fused['train'],ix).requires_grad_(True);y=meta['train']['labels'][ix].cuda()
    opt=torch.optim.SGD(model.gate.parameters(),lr=.01,momentum=.9,weight_decay=.0001);grads=[]
    for step in range(2):
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):loss=torch.nn.functional.cross_entropy(model(f).float(),y)
        loss.backward();g={n:float(p.grad.norm()) for n,p in model.gate.named_parameters()}
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.gate.parameters())
        assert g['net.2.weight']>0 and g['net.2.bias']>0
        if step:assert all(v>0 for v in g.values())
        assert f.grad is None and all(p.grad is None for n,p in model.named_parameters() if not n.startswith('gate.'))
        opt.step();grads.append(g)
    assert readonly_hash(model)==rh
    model.load_state_dict(initial,strict=True);model.zero_grad(set_to_none=True)
    z2,w2=predict(model,fused['val']);assert np.array_equal(z2,z) and np.array_equal(w2,w)
    torch.save({'state_dict':initial,'trained':False,'head_checkpoint_sha256':cfg['head_checkpoint_sha256']},P/'initial_readout.pt')
    assert all(sha(f)==h for f,h in sources.items()) and all(sha(f)==h for f,h in caches.items())
    save(OWNED/'passed.json',{'state':'passed','time':now(),'all79_initial_logits_exact':True,'initial_max_logit_difference':0.0,
        'initial_max_probability_difference':pd,'initial_prediction_changes':0,'weights_all_one':True,
        'trainable_parameters':6572,'train_records_unique':610,'balanced_rows':1168,'train_class_support':torch.bincount(meta['train']['labels'],minlength=4).tolist(),
        'val_records':79,'train_val_pair_and_individual_modality_disjoint':True,'fixed_allowlist_train_val_only':True,
        'initial_first_layer_gradient_zero_expected':True,'gradient_norms':grads,'second_backward_all_gate_gradients_nonzero':True,
        'frozen_demo_state_sha256':before,'frozen_readout_state_sha256':rh,'frozen_parameters_buffers_unchanged':True,
        'frozen_BN_eval_during_training_and_validation':True,'source_inputs_unchanged':True,'no_Test':True,
        'smoke_state_discarded':True,'initial_readout_state_sha256':tensor_hash(initial.items()),'initial_readout_file_sha256':sha(P/'initial_readout.pt')})
    os.sync()

def passed_rules(m,cfg):
    q=cfg['acceptance'];rec=m['recall']
    return (round(m['accuracy']*79)>=q['minimum_correct'] and m['mS2']>=q['minimum_mS2'] and
        rec[0]>=q['minimum_no_amd_recall'] and rec[1]>=q['minimum_dry_recall'] and
        rec[2]>=q['minimum_pcv_recall'] and rec[3]>=q['minimum_wet_recall'])

def run():
    global OWNED
    OWNED=P/'run';OWNED.mkdir();save(OWNED/'started.json',{'time':now(),'pid':os.getpid(),'phase':'gate_only_training','seed':0})
    assert read(P/'formal_launch_review.json')['state']=='passed'
    cfg,old,sources,meta,mm,demo,model=context();pre=read(P/'prepare/passed.json');assert pre['state']=='passed'
    assert sources==read(P/'prepare/source_manifest.json')
    caches=read(P/'prepare/cache_manifest.json');assert all(sha(f)==h for f,h in caches.items())
    fused={s:np.load(P/f'cache/{s}_fused.npy',allow_pickle=False) for s in ['train','val']}
    init=torch.load(P/'initial_readout.pt',map_location='cpu',weights_only=True)
    assert not init['trained'] and sha(P/'initial_readout.pt')==pre['initial_readout_file_sha256']
    model.load_state_dict(init['state_dict'],strict=True);model.cuda().train()
    assert tensor_hash(model.state_dict().items())==pre['initial_readout_state_sha256']
    frozen=readonly_hash(model);opt=torch.optim.SGD(model.gate.parameters(),**{k:v for k,v in cfg['optimizer'].items() if k!='name'})
    assert {id(p) for p in model.parameters() if p.requires_grad}=={id(p) for g in opt.param_groups for p in g['params']}
    save(OWNED/'initialization.json',{'time':now(),'trainable_parameters':6572,'initial_readout_state_sha256':pre['initial_readout_state_sha256'],
        'frozen_readout_state_sha256':frozen,'optimizer_only_gate':True,'config_sha256':sha(P/'config.json')})
    best=None;candidate=None;rows=[]
    def validation(step):
        nonlocal best,candidate
        full_hash=tensor_hash(model.state_dict().items());s,w=predict(model,fused['val'])
        assert tensor_hash(model.state_dict().items())==full_hash
        y=meta['val']['labels'].numpy();m=evaluate(s,y)['metrics']['softmax']
        ce=float(torch.nn.functional.cross_entropy(torch.from_numpy(s),torch.from_numpy(y)))
        row={'iteration':step,'time':now(),'metrics':m,'validation_CE':ce,'development_rules_passed':passed_rules(m,cfg),
             'readout_state_sha256':full_hash,'frozen_readout_unchanged':readonly_hash(model)==frozen}
        payload={'state_dict':state(model),'iteration':step,'config_sha256':sha(P/'config.json'),'head_checkpoint_sha256':cfg['head_checkpoint_sha256']}
        if best is None or m['mAP']>best['metrics']['mAP']:
            best=dict(row);torch.save(payload,OWNED/'best_mAP.pt')
        if row['development_rules_passed'] and (candidate is None or m['mAP']>candidate['metrics']['mAP']):
            candidate=dict(row);torch.save(payload,OWNED/'best_candidate.pt')
        row['best_mAP_iteration']=best['iteration'];rows.append(row)
        save(OWNED/f'validation_step{step:04d}.json',row)
        np.savez_compressed(OWNED/f'validation_step{step:04d}.npz',ids=np.array(meta['val']['ids']),labels=y,scores=s,weights=w)
        print(json.dumps({'phase':'validation','step':step,'mAP':m['mAP'],'mS2':m['mS2'],'correct':round(m['accuracy']*79),
             'recall':m['recall'],'candidate':row['development_rules_passed']}),flush=True)
    validation(0)
    original=np.load(P/'prepare/original_val.npz',allow_pickle=False)
    assert np.array_equal(np.load(OWNED/'validation_step0000.npz')['scores'],original['scores'])
    rng=torch.Generator().manual_seed(0);balanced=meta['balanced_index'];perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0
    with (OWNED/'training.jsonl').open('x') as log:
        for step in range(1,cfg['updates']+1):
            if cursor>=len(perm):perm=balanced[torch.randperm(len(balanced),generator=rng)];cursor=0
            ix=perm[cursor:cursor+8];cursor+=8;assert len(ix)==8
            f=fused_batch(fused['train'],ix.numpy());y=meta['train']['labels'][ix].cuda()
            lr=.01*step/147 if step<=147 else 1e-6+(.01-1e-6)*.5*(1+math.cos(math.pi*(step-147)/(1470-147)))
            opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):s,w=model(f,True);loss=torch.nn.functional.cross_entropy(s.float(),y)
            loss.backward();assert torch.isfinite(loss)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.gate.parameters())
            assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('gate.'))
            opt.step();assert readonly_hash(model)==frozen
            entry={'iteration':step,'lr':lr,'train_CE':float(loss.detach()),'indices':ix.tolist(),'labels':y.cpu().tolist(),
                   'gate_gradient_norms':{n:float(p.grad.norm()) for n,p in model.gate.named_parameters()},'weights_min':float(w.detach().min()),'weights_max':float(w.detach().max())}
            log.write(json.dumps(entry)+'\n')
            if step%20==0:
                log.flush();save(OWNED/f'status_step{step:04d}.json',{'time':now(),**entry})
            if step in cfg['validation_steps']:log.flush();validation(step)
    torch.save({'state_dict':state(model),'iteration':1470,'config_sha256':sha(P/'config.json')},OWNED/'final_readout.pt')
    assert len(rows)==11 and best=={k:v for k,v in max(rows,key=lambda x:x['metrics']['mAP']).items() if k!='best_mAP_iteration'}
    assert all(sha(f)==h for f,h in sources.items()) and all(sha(f)==h for f,h in caches.items())
    assert readonly_hash(model)==frozen and tensor_hash(demo.state_dict().items())==cfg['head_state_sha256']
    summary={'state':'completed','time':now(),'seed':0,'iterations':1470,'trainable_parameters':6572,'best_mAP':best,
        'best_candidate':candidate,'candidate_exists':candidate is not None,'final':rows[-1],
        'gate_parameters_changed':any(not torch.equal(t,init['state_dict'][n]) for n,t in state(model).items() if n.startswith('gate.')),
        'frozen_readout_unchanged':True,'frozen_demo_unchanged':True,'source_inputs_unchanged':True,'cache_unchanged':True,
        'no_Test':True,'server_kept_on':True,'checkpoints':{f.name:sha(f) for f in OWNED.glob('*.pt')}}
    save(OWNED/'completed.json',summary);os.sync();print(json.dumps({'state':'completed','candidate_exists':candidate is not None}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','run']);args=parser.parse_args()
    try:globals()[args.phase]()
    except Exception as exc:
        if OWNED is not None:save(OWNED/'failed.json',{'state':'failed','time':now(),'error':str(exc),'traceback':traceback.format_exc()})
        os.sync();raise
