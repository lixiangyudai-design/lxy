"""Read-only source/cache and historical batch-pair audit; no torch/model execution."""
from pathlib import Path
import ast, collections, csv, datetime, hashlib, json, sys, urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
START = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
READS = {}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(rel):
    p = ROOT / rel
    raw = p.read_bytes()
    READS[str(p)] = dict(path=str(p), sha256_before=sha(raw), bytes=len(raw))
    return raw

def js(rel):
    return json.loads(read(rel))

def txt(rel):
    return read(rel).decode('utf-8-sig')

def save(name, value):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

def table(name, rows):
    assert rows
    with (OUT / name).open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def http(url):
    req = urllib.request.Request(url, headers={'User-Agent':'EI-read-only-interface-audit'})
    with urllib.request.urlopen(req, timeout=25) as response:
        raw = response.read(1_000_001)
    assert len(raw) <= 1_000_000
    return raw

def main():
    source_names = [
        'nets/ei_fusion.py','nets/base_net.py','nets/processor.py','nets/optimizer.py',
        'data/dataset.py','data/dataloader.py','trainer.py',
        'reproduction/smsa_patch_adapter.py','reproduction/smsa_frozen_repair.py',
        'reproduction/smsa_frozen_seed0_20261019.py',
        'reproduction/msra_scale_condition_control_20261031/model_control.py',
        'reproduction/msra_scale_condition_control_20261031/run_trial.py',
        'reproduction/msra_scale_condition_control_20261031/mean_validation.py']
    sources = {rel:txt(rel) for rel in source_names}
    for rel, code in sources.items(): ast.parse(code, filename=rel)
    assert 'route_feature = route_feature.detach()' in sources['nets/ei_fusion.py']
    assert 'out_scores = out_scores.detach()' in sources['nets/ei_fusion.py']
    assert "second_features[modality] = {'cls': x[:, :1]}" in sources['nets/ei_fusion.py']
    assert 'return out_scores, first_scores, second_scores, route_weight' in sources['nets/ei_fusion.py']
    assert 'return tokens + delta' in sources['reproduction/smsa_patch_adapter.py']
    assert 'self.model.eval()' in sources['reproduction/msra_scale_condition_control_20261031/model_control.py']
    verified='reproduction/msra_scale_condition_control_20261031/verified_download/A_MSRA/'
    init=js(verified+'initialization.json'); completed=js(verified+'completed.json')
    cfg=js(verified+'fusion_control.json')
    protocol=js('reproduction/msra_scale_condition_control_20261031/protocol.json')
    assert cfg['training_params']==protocol['training_params']
    assert completed['base_state_unchanged'] and init['parameters']==198016
    ckpt=read(verified+'endpoint147_adapter.pt')
    assert sha(ckpt)==completed['checkpoint_sha256']
    source_check=js('reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/source_checks.json')
    hash_check=[]
    for rel in source_names:
        recorded=init['source_input_sha256'].get('/root/autodl-tmp/ei_reproduction_20261017/code/'+rel)
        if recorded is None: recorded=source_check['source_SHA256'].get(rel)
        actual=READS[str(ROOT/rel)]['sha256_before']
        if recorded is not None: assert recorded==actual,rel
        hash_check.append(dict(path=rel,sha256=actual,historical_sha256=recorded or 'NOT_AVAILABLE',
                               historical_match=True if recorded is not None else 'NOT_AVAILABLE'))
    table('source_version_comparison.csv',hash_check)

    mapping=js('datasplit/mapping_mmc-amd.json'); inv={v:k for k,v in mapping.items()}
    annotation={}; class_rows=[]
    for split,rel in [('train','datasplit/mmc-amd_train_balance/anno.txt'),('val','datasplit/mmc-amd_val/anno.txt')]:
        lines=[line.split('\t') for line in txt(rel).splitlines() if line.strip()]
        assert all(len(line)==2 for line in lines)
        unique={}
        for rid,label in lines:
            assert rid not in unique or unique[rid]==label
            unique[rid]=label
        annotation[split]=unique
        for c in mapping:
            class_rows.append(dict(split=split,class_name=c,rows=sum(label==c for _,label in lines),
                unique_records=sum(label==c for label in unique.values()),patient_count='UNKNOWN'))
        path='/root/autodl-tmp/ei_reproduction_20261017/code/'+rel
        assert READS[str(ROOT/rel)]['sha256_before']==init['source_input_sha256'][path]
    assert len(annotation['train'])==610 and len(annotation['val'])==79
    assert not (annotation['train'].keys() & annotation['val'].keys())
    table('record_class_counts.csv',class_rows)

    batches=js(verified+'training_batch_trace.json')
    batch_rows=[]; anchor_rows=[]; class_stats=collections.defaultdict(collections.Counter)
    for batch in batches:
        ids=batch['ids'];labels=batch['labels'];n=len(ids)
        assert n==len(labels)
        for rid,label in zip(ids,labels): assert mapping[annotation['train'][rid]]==label
        singleton=0; no_distinct=0; only_dup=0; edges=0; duplicate_edges=0
        for i,(rid,c) in enumerate(zip(ids,labels)):
            p=[j for j in range(n) if j!=i and labels[j]==c]
            distinct=[j for j in p if ids[j]!=rid]
            unique_positive_ids=len({ids[j] for j in distinct})
            st=class_stats[c];st['anchors']+=1
            st['no_same_class_other_row']+=not p
            st['no_distinct_record_positive']+=not distinct
            st['only_duplicate_positives']+=bool(p) and not distinct
            st['same_class_other_row_edges']+=len(p)
            st['same_record_positive_edges']+=len(p)-len(distinct)
            singleton+=not p;no_distinct+=not distinct;only_dup+=bool(p) and not distinct
            edges+=len(p);duplicate_edges+=len(p)-len(distinct)
            anchor_rows.append(dict(step=batch['step'],slot=i,record_id=rid,class_name=inv[c],
                batch_size=n,same_class_other_rows=len(p),different_record_positive_rows=len(distinct),
                unique_positive_record_ids=unique_positive_ids,
                only_duplicate_record_positives=bool(p) and not distinct))
        batch_rows.append(dict(step=batch['step'],batch_size=n,unique_records=len(set(ids)),
            duplicate_rows=n-len(set(ids)),no_same_class_other_row=singleton,
            no_distinct_record_positive=no_distinct,only_duplicate_positives=only_dup,
            directed_positive_edges=edges,directed_duplicate_positive_edges=duplicate_edges))
    assert len(batches)==147
    table('historical_batch_positive_pairs.csv',batch_rows)
    table('historical_anchor_positive_pairs.csv',anchor_rows)
    table('historical_class_positive_pairs.csv',[
        dict(class_name=inv[c],**dict(st)) for c,st in sorted(class_stats.items())])
    pair_summary=dict(batches=len(batches),anchors=sum(r['batch_size'] for r in batch_rows),
        duplicate_batches=sum(r['duplicate_rows']>0 for r in batch_rows),
        duplicate_rows=sum(r['duplicate_rows'] for r in batch_rows),
        no_same_class_other_row=sum(r['no_same_class_other_row'] for r in batch_rows),
        no_distinct_record_positive=sum(r['no_distinct_record_positive'] for r in batch_rows),
        only_duplicate_positives=sum(r['only_duplicate_positives'] for r in batch_rows),
        directed_positive_edges=sum(r['directed_positive_edges'] for r in batch_rows),
        directed_duplicate_positive_edges=sum(r['directed_duplicate_positive_edges'] for r in batch_rows),
        scope='Historical A_MSRA actual147 batches; not new sampling, not patients, not SupCon training')

    cache_dir='reproduction/ei_oct_multi_instance_zero_train_20261025/layout_consistent_run/'
    cache_hashes=js(cache_dir+'server_result_SHA256.json')
    cache_rows=[]; cache_alignment={};val_mean=None
    for split in ['train','val']:
        rel=cache_dir+split+'_per_OCT_CLS.npz'; raw=read(rel)
        assert sha(raw)==cache_hashes[split+'_per_OCT_CLS.npz']
        with np.load(ROOT/rel,allow_pickle=False) as z:
            for key in z.files:
                a=z[key]
                cache_rows.append(dict(path=rel,key=key,shape=str(a.shape),dtype=str(a.dtype),
                    sha256=sha(raw),autograd_graph='ABSENT_SAVED_NUMPY_ARRAY',
                    source_type='TRAIN_IN_SAMPLE' if split=='train' else 'REUSED_DEVELOPMENT_VAL'))
            ids=z['ids'].tolist();y=z['labels'];offsets=z['offsets'];counts=z['candidate_counts']
            assert len(ids)==len(set(ids))==len(annotation[split])
            assert set(ids)==set(annotation[split])
            assert [mapping[annotation[split][rid]] for rid in ids]==y.tolist()
            assert np.array_equal(np.diff(offsets),counts)
            assert offsets[0]==0 and offsets[-1]==len(z['features'])
            assert z['features'].shape[1]==768 and np.isfinite(z['features']).all()
            cache_alignment[split]=dict(records=len(ids),instance_features=len(z['features']),
                feature_dim=768,IDs_labels_offsets_pass=True,source_file_sha256_pass=True)
            if split=='val':val_mean={k:z[k].copy() for k in ['ids','labels','single_logits','mean_logits']}
    rel=verified+'validation_step0147.npz';read(rel)
    with np.load(ROOT/rel,allow_pickle=False) as z:
        assert np.array_equal(z['ids'],val_mean['ids']) and np.array_equal(z['labels'],val_mean['labels'])
        assert np.array_equal(z['mean'],val_mean['mean_logits'])
        assert np.array_equal(z['single'],val_mean['single_logits'])
    table('cache_inventory.csv',cache_rows)
    grads=js(verified+'training_gradient_probes.json')
    grad_summary=[]
    for step in sorted({r['step'] for r in grads}):
        rows=[r for r in grads if r['step']==step]
        assert all(np.isfinite(r['gradient_norm']) for r in rows)
        grad_summary.append(dict(step=step,parameter_tensors=len(rows),
            nonzero_tensor_norms=sum(r['gradient_norm']>0 for r in rows),
            source='SAVED_ORIGINAL_CE_TRAINING_NOT_NEW_SUPCON_GRADIENT_TEST'))
    table('historical_CE_gradient_evidence.csv',grad_summary)

    # Only three small official code files, pinned to a commit; never imported/executed.
    reference_dir=OUT/'reference_sources';reference_dir.mkdir(exist_ok=False)
    api_url='https://api.github.com/repos/HobbitLong/SupContrast/commits/master'
    commit_raw=http(api_url);commit=json.loads(commit_raw)['sha']
    (reference_dir/'commit_metadata.json').write_bytes(commit_raw)
    refs=[]
    for rel in ['losses.py','main_supcon.py','networks/resnet_big.py']:
        url=f'https://raw.githubusercontent.com/HobbitLong/SupContrast/{commit}/{rel}'
        raw=http(url);filename=rel.replace('/','__')+'.reference.txt'
        (reference_dir/filename).write_bytes(raw)
        ast.parse(raw.decode('utf-8'),filename=rel)
        refs.append(dict(repository='HobbitLong/SupContrast',commit=commit,source=rel,url=url,
            saved_as=str(reference_dir/filename),sha256=sha(raw),bytes=len(raw),execution='NOT_EXECUTED'))
    table('official_reference_sources.csv',refs)

    connection_rows=[
      ('first_stage_CLS','[B,768]','NO','NO','NO','Before MSRA; frozen original first stage','nets/ei_fusion.py:63-78'),
      ('pre_adapter_patch','[B,1024,768]','NO','NO','NO','Earlier activations do not depend on downstream MSRA','reproduction/smsa_patch_adapter.py:80-88'),
      ('adapter_hidden_or_residual','[B,1024,64] or [B,1024,768]','YES_CONDITIONAL','NO','INDIRECT_ONLY','Connected but not the actual classifier input; zero residual normalization risk','reproduction/smsa_patch_adapter.py:49-57'),
      ('live_second_stage_CLS_before_fc','[B,768] each modality','YES_STRUCTURAL_NOT_MEASURED','NO','YES_FORWARD_ONLY','Recommended loss-only side tap, no detach/no_grad/inference mode','nets/ei_fusion.py:102-113'),
      ('second_stage_logits','[B,4] each modality','YES_STRUCTURAL_NOT_MEASURED','NO','YES_FORWARD_ONLY','Differentiable but compresses768 dims to4; not preferred SupCon representation','nets/ei_fusion.py:111-113'),
      ('route_input_detached','[B,1536]','NO','NO','NO','Original route_feature.detach blocks path','nets/ei_fusion.py:123-126'),
      ('route_probabilities','[B,2]','NO','NO','NO','Frozen router and detached features; not disease embedding','nets/ei_fusion.py:123-126'),
      ('final_fused_logits','[B,4]','NO','NO','NO','Both score and route-feature paths detached; frozen router','nets/ei_fusion.py:123-130'),
      ('saved_postnorm_CLS','[952,768] train OCT instances','NO','NO','NO','NumPy cache has no link to MSRA; new leaf requires_grad does not reconnect upstream','layout_consistent_run/train_per_OCT_CLS.npz'),
      ('current_mean_validation_hook','[B,768]','NO','NO','YES_INFERENCE_ONLY','inference_mode plus detached saved CLS; cannot reuse directly as differentiable trainer','mean_validation.py:29-83')]
    table('loss_attachment_path_matrix.csv',[dict(tap=a,shape=b,gradient_to_MSRA=c,
        gradient_to_frozen_original_parameters=d,can_change_original_predictions_after_MSRA_update=e,
        reason=f,evidence=g) for a,b,c,d,e,f,g in connection_rows])

    for p,row in READS.items():
        row['sha256_after']=sha(Path(p).read_bytes())
        row['unchanged']=row['sha256_before']==row['sha256_after']
        assert row['unchanged']
    table('input_SHA256.csv',list(READS.values()))
    result=dict(status='STATIC_PATH_REVIEW_PASSED_RUNTIME_SUPCON_GRADIENT_NOT_RUN',
        decision='GO_FOR_NO_UPDATE_IMPLEMENTATION_PREFLIGHT_ONLY_NOT_TRAINING',
        pair_summary=pair_summary,cache_alignment=cache_alignment,
        historical_A_single_and_mean_logits_exact=True,historical_CE_gradients=grad_summary,
        original_base_checkpoint=dict(path=protocol['base_checkpoint'],sha256=protocol['base_checkpoint_sha256'],
            status='HISTORICAL_VERIFIED_REFERENCE_NOT_READ_ON_SERVER_THIS_TURN'),
        current_adapter_checkpoint=dict(sha256=sha(ckpt),file_hash_verified=True,
            tensor_load='NOT_RUN_THIS_TURN',original_base_state_historical=completed['base_state_unchanged']),
        official_reference_commit=commit,all_read_historical_inputs_unchanged=True,
        new_parameters_for_recommended_loss_only_tap=0,
        unresolved=['Actual SupCon-only MSRA gradients and CE/SupCon cosine NOT_MEASURED',
                    'Temperature/loss weight/budget NOT_FIXED',
                    'Training record duplicate handling must be fixed before any experiment',
                    'No independent patient validation and no proof of extra classification benefit'],
        scope=dict(model_forwards=0,backwards=0,optimizers_created=0,updates=0,
                   GPU_tasks=0,server_connections=0,test_access=0,classification_metrics_recomputed=0))
    save('audit_summary.json',result)
    save('execution_log.json',dict(start=START,end=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        command=[sys.executable,str(Path(__file__).resolve())],reads=list(READS),official_source_requests=[api_url]+[r['url'] for r in refs],
        no_import_or_execution_of_torch_or_project_models=True,scope=result['scope'],
        missing=['Full base checkpoint not present at the historical server path locally; not requested remotely',
                 'No existing SupCon gradient results; not generated'],
        stop_reason='Read-only suitability review complete; implementation and gradient preflight require a later task'))
    print(json.dumps(dict(status=result['status'],pairs=pair_summary,read_files=len(READS),
        official_commit=commit,output=str(OUT)),ensure_ascii=False))

if __name__=='__main__':main()
