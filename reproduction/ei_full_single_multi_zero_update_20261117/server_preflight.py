"""Fixed real-training-batch preflight. No optimizer, update or evaluation split."""
from pathlib import Path
import os, sys, json, time, hashlib, random, csv, traceback, subprocess, io
os.environ.setdefault('EI_USE_SDPA', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT/'reproduction/ei_module2_bag_consistent_revision_20261116')]
import numpy as np
import torch
from bag_data import RecordOCTBags, collate_bags, BagBatch
from bag_forward import BagMeanForward, original_ei_loss_parts
from trainable_bag_forward import TrainableBagForward


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(name, value):
    with (HERE/name).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
def emit(value): print(json.dumps(value, ensure_ascii=True, allow_nan=False), flush=True)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def statehash(state):
    h=hashlib.sha256()
    for n,v in sorted(state.items()):
        v=v.detach().cpu().contiguous()
        h.update(n.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def csvsave(name, rows):
    with (HERE/name).open('x', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, list(rows[0]));w.writeheader();w.writerows(rows)
def group(n):
    return '.'.join(n.split('.')[:2]) if n.startswith(('first_backbones.', 'second_backbones.', 'projs_cls.')) else 'route'
def compare(a,b,name):
    values=[('fusion',a[0],b[0]),('route',a[3],b[3])]
    values += [(f'stage{stage}_m{m}',a[stage][m],b[stage][m]) for stage in (1,2) for m in (0,1)]
    differences={n:float((x.detach().float()-y.detach().float()).abs().max()) for n,x,y in values}
    if not all(torch.equal(x,y) for n,x,y in values):
        raise AssertionError(('EXACT_EQUIVALENCE_FAILED', name, differences))
    return dict(check=name, status='PASS_BITWISE', max_differences=differences)
def selected_indices(rows):
    # Fixed engineering coverage: all classes plus largest bag, never any val label.
    chosen=[]
    for label in ('no_amd','dry_amd','pcv','wet_amd'):
        chosen.append(next(i for i,(rid,y) in enumerate(rows) if y==label))
    largest=max(range(len(rows)), key=lambda i:len(rows[i][0].split(',')[1].split()))
    if largest not in chosen: chosen.append(largest)
    for i in range(len(rows)):
        if rows[i][0] not in {rows[j][0] for j in chosen}: chosen.append(i)
        if len(chosen)==8: break
    return chosen


def main():
    started=time.monotonic()
    assert not (HERE/'started.json').exists(), 'No automatic retry of a started preflight'
    save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='ZERO_UPDATE_TRAIN_INPUT_ONLY'))
    p=read(HERE/'protocol_locked.json')
    for name,h in p['new_code_SHA256'].items(): assert sha(HERE/name)==h,name
    src=ROOT/'reproduction'/p['upstream_run']
    old=read(src/'protocol_locked.json')
    for name,h in old['code_SHA256'].items(): assert sha(ROOT/name)==h,name
    before_sources={name:sha(ROOT/name) for name in old['code_SHA256']}
    init=read(src/'stages/EI/initialization.json')
    for name,h in p['input_SHA256'].items(): assert sha(src/name)==h,name
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(), 'GPU occupied'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    from data import build_dataloader
    from nets import build_model
    torch.set_num_threads(4)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    cfg=read(src/'configs/EI.json')
    cfg['paths']['image_root']=read(src/'runtime_verified.json')['image_root']
    # Match original construction order (DataLoader before model), but do not
    # iterate the loader or construct the training Processor/optimizer.
    loader=build_dataloader(cfg['paths'],cfg['training_params'],cfg['augmentation_params'],
                            'fit_balance',str(src/'mapping.json'),True)
    base=loader.dataset
    assert len(base)==936
    proc=build_model(cfg['training_params']['net'],cfg['training_params'],False,'mmc',0)
    ei=proc.model
    assert sorted(n for n,t in ei.named_parameters() if t.requires_grad)==init['trainable_names']
    assert sum(t.numel() for t in ei.parameters() if t.requires_grad)==7099026
    initial_hash=statehash(ei.state_dict())
    assert initial_hash==init['initial_state_SHA256'], ('INITIAL_STATE_MISMATCH',initial_hash,init['initial_state_SHA256'])
    allowed=set(init['trainable_names'])
    frozen_hash=statehash({n:t for n,t in ei.state_dict().items() if n not in allowed})
    assert frozen_hash==init['frozen_SHA256']
    save('initialization_verified.json',dict(state='PASS',initial_state_SHA256=initial_hash,
         frozen_SHA256=frozen_hash,trainable_parameters=7099026,trainable_tensors=len(allowed),optimizer_created=False))
    emit(dict(phase='initialization',state='PASS_EXACT_ORIGINAL_INITIALIZATION'))
    stochastic=[];batchnorm=[]
    for name,m in ei.named_modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm): batchnorm.append(name)
        if isinstance(m,torch.nn.Dropout) and m.p>0: stochastic.append(name)
        if getattr(m,'sample_drop_ratio',0)>0: stochastic.append(name)
    assert not batchnorm and not stochastic, ('MICROBATCH_SEMANTICS_NEED_REVIEW',batchnorm,stochastic)
    source_rows=[line.split('\t') for line in (src/'collections/fit_unique/anno.txt').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    fit_ids={r for r,y in source_rows};split=read(src/'split_locked.json')
    assert fit_ids==set(split['fit_ids']) and not(fit_ids&set(split['holdout_ids']))
    indices=selected_indices(base.lst)
    dataset=RecordOCTBags(base)
    # Reseed data construction separately; this is an engineering batch, not a new split.
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    records=[dataset[i] for i in indices]
    assert set(r['record_id'] for r in records)<=fit_ids
    assert len({r['record_id'] for r in records})==8
    save('training_batch_manifest.json',dict(selection='first occurrence of each class, first max-K record, then first unused; no val',
         indices=indices,records=[dict(record_id=r['record_id'],label=int(r['label']),
         OCT_count=len(r['oct_bag']),anchor_index=r['anchor_index'],paths=list(r['oct_paths'])) for r in records],
         patient_mapping='UNKNOWN',used_evaluation_images=False))
    ei.cuda().eval();batch=collate_bags(records).to('cuda')
    efficient=TrainableBagForward(ei,False)
    checks=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        native=ei(batch.anchors)
        out=efficient(batch,'single')
        checks.append(compare(native,out,'batch8_single_vs_native'))
        reference,rd=BagMeanForward(ei)(batch,'mean',True)
        current,cd=efficient(batch,'mean',True)
        checks.append(compare(reference,current,'batch8_mean_vs_existing_bag_reference'))
        for key in ('CFP_CLS','pooled_OCT_CLS'):
            assert torch.equal(rd[key],cd[key]),key
        for m in (0,1):
            assert torch.equal(cd['INT_prompts'][m],rd['INT_prompts'][f'{m}_{1-m}'])
        assert int(cd['candidate_mask'].sum())==sum(batch.counts)
        for record in records:
            one=collate_bags([record]).to('cuda')
            anchor_only=BagBatch(one.record_ids,one.anchors,(one.anchors[1][0],),one.labels,
                                  ((one.oct_paths[0][one.anchor_indices[0]],),),(0,))
            checks.append(compare(efficient(anchor_only,'single'),efficient(anchor_only,'mean'),'K1_identity'))
    del native,out,reference,rd,current,cd,batch,one,anchor_only
    torch.cuda.empty_cache()
    ei.train();assert all(m.training for m in ei.modules())
    cp=TrainableBagForward(ei,True)
    # Confirm that checkpointing itself is forward-identical on a real max-K record.
    max_record=max(records,key=lambda r:len(r['oct_bag']))
    one=collate_bags([max_record]).to('cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        direct=efficient(one,'mean')
        checkpointed=cp(one,'mean')
        checks.append(compare(direct,checkpointed,'train_mode_checkpoint_vs_no_checkpoint'))
    del direct,checkpointed,one
    torch.cuda.empty_cache()
    save('forward_equivalence.json',dict(status='PASS_BITWISE_ALL',checks=checks,
         source='same eight training records; no heldout, 79 or Test',batchnorm_modules=batchnorm,nonzero_stochastic_layers=stochastic))
    emit(dict(phase='forward_equivalence',state='PASS_BITWISE',checks=len(checks)))
    names=[n for n,t in ei.named_parameters() if t.requires_grad]
    params=[t for n,t in ei.named_parameters() if t.requires_grad]
    gradients=[];resources=[]
    for mode in ('single','mean'):
        ei.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        ts=time.monotonic();losses=[]
        for ix,record in enumerate(records):
            micro=collate_bags([record]).to('cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs,details=cp(micro,mode,True)
                parts=original_ei_loss_parts(outputs,micro.labels,cfg['training_params'])
                components=dict(fusion=parts['fusion'],route=parts['route'],
                                first_aux=parts['first_0']+parts['first_1'],
                                second_aux=parts['second_0']+parts['second_1'])
                loss=sum(parts.values())
                assert torch.equal(outputs[2][1],ei.second_backbones['1'].fc(details['pooled_OCT_CLS']))
            assert torch.isfinite(loss).all()
            if ix==0:
                for kind,value in components.items():
                    gs=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
                    summary={}
                    for n,g in zip(names,gs):
                        row=summary.setdefault(group(n),dict(sum_squared=0.,covered=0,nonzero=0))
                        if g is not None:
                            assert torch.isfinite(g).all(),(mode,kind,n)
                            row['sum_squared']+=float(g.float().square().sum());row['covered']+=1
                            row['nonzero']+=int(bool(torch.count_nonzero(g)))
                            if kind in ('fusion','route'): assert group(n)=='route',(kind,n)
                    for key,row in summary.items():
                        gradients.append(dict(mode=mode,loss_component=kind,group=key,
                              norm=row['sum_squared']**.5,covered_tensors=row['covered'],nonzero_tensors=row['nonzero'],scope='first diagnostic training record'))
                    del gs
            (loss/8).backward();losses.append(float(loss.detach()))
            assert all(t.grad is None for n,t in ei.named_parameters() if n not in allowed)
            assert all(t.grad is None or torch.isfinite(t.grad).all() for t in params)
            del outputs,details,parts,components,loss,micro
        missing=[n for n,t in zip(names,params) if t.grad is None]
        assert not missing,('MISSING_TOTAL_GRADIENT',mode,missing)
        by_group={}
        for n,t in zip(names,params):
            by_group[group(n)]=by_group.get(group(n),0.)+float(t.grad.float().square().sum())
        assert all(v>0 for v in by_group.values()),('ZERO_GROUP_GRADIENT',mode,by_group)
        for key,v in by_group.items():
            gradients.append(dict(mode=mode,loss_component='all_original_losses_accumulated8',group=key,
                                  norm=v**.5,covered_tensors=sum(group(n)==key for n in names),
                                  nonzero_tensors=sum(group(n)==key and bool(torch.count_nonzero(t.grad)) for n,t in zip(names,params)),
                                  scope='8 microbatches, no update'))
        torch.cuda.synchronize()
        resources.append(dict(mode=mode,records=8,microbatch_records=1,effective_record_batch=8,
             activation_checkpointing=True,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-ts,
             loss_mean=sum(losses)/8,parameter_updates=0))
        emit(dict(phase='gradients',state='PASS',**resources[-1]))
        ei.zero_grad(set_to_none=True)
    csvsave('gradient_paths.csv',gradients);csvsave('memory_and_runtime.csv',resources)
    assert all(t.grad is None for t in ei.parameters())
    assert statehash(ei.state_dict())==initial_hash,'MODEL_STATE_CHANGED'
    assert statehash({n:t for n,t in ei.state_dict().items() if n not in allowed})==frozen_hash
    # Save only initial trainable values; no learned output or old weight file is changed.
    delta={n:t.detach().cpu().clone() for n,t in ei.state_dict().items() if n in allowed}
    payload=dict(state=delta,reference_relative=str((src/'checkpoints/EI/runs_0/best_model.pkl').relative_to(ROOT)),
                 reference_SHA256=p['input_SHA256']['checkpoints/EI/runs_0/best_model.pkl'],
                 frozen_SHA256=frozen_hash,reconstructed_state_SHA256=initial_hash,
                 purpose='INITIAL_STATE_STORAGE_RECONSTRUCTION_TEST_ONLY',updates=0)
    buf=io.BytesIO();torch.save(payload,buf)
    with (HERE/'initial_trainable_delta.pt').open('xb') as f:f.write(buf.getbuffer())
    del payload,buf,delta
    reference=torch.load(src/'checkpoints/EI/runs_0/best_model.pkl',map_location='cpu',weights_only=True)
    packed=torch.load(HERE/'initial_trainable_delta.pt',map_location='cpu',weights_only=True)
    assert statehash({n:t for n,t in reference.items() if n not in allowed})==frozen_hash
    assert set(packed['state'])==allowed
    reference.update(packed['state'])
    assert statehash(reference)==initial_hash,'DELTA_RECONSTRUCTION_MISMATCH'
    del reference,packed
    for name,h in before_sources.items():assert sha(ROOT/name)==h,name
    for name,h in p['input_SHA256'].items():assert sha(src/name)==h,name
    result=dict(status='PASS_ZERO_UPDATE_ENGINEERING_PREFLIGHT',parameter_updates=0,
                optimizer_created=False,original_sources_unchanged=True,original_checkpoints_unchanged=True,
                initial_state_reproduced_exact=True,model_state_before_after_SHA256=initial_hash,
                frozen_before_after_SHA256=frozen_hash,all_gradients_cleared=True,
                inference_reference_equivalence='BITWISE',original_detach_preserved=True,
                gradient_coverage='all 790 trainable tensors have gradients; all 7 groups nonzero',
                memory_scope='one fixed batch of 8 unique fit records, including max-K=5; not all training batches',
                storage=dict(delta_bytes=(HERE/'initial_trainable_delta.pt').stat().st_size,
                             delta_SHA256=sha(HERE/'initial_trainable_delta.pt'),strict_full_state_reconstruction=True),
                resources=resources,seconds=time.monotonic()-started,training_started=False,
                train_records_only=True,heldout122=False,development79=False,Test=False,
                no_efficacy_claim=True,no_automatic_training=True)
    save('completed.json',result);emit(result)


if __name__=='__main__':
    try:main()
    except Exception:
        save(f'FAILED_{time.time_ns()}.json',dict(status='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc(),updates=0))
        raise
