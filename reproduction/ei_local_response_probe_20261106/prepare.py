"""Create this task's immutable payload and lock one bounded diagnostic protocol."""
from pathlib import Path
import ast, hashlib, json, shutil
from datetime import datetime, timezone, timedelta
H=Path(__file__).resolve().parent; R=H.parent.parent
REMOTE='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'+H.name
P=R/'reproduction/proker_zero_optimizer_interface_20261105'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(name,obj):
    if (H/name).exists():
        assert json.loads((H/name).read_text(encoding='utf-8-sig'))==obj,name
        return
    with (H/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def copy(a,b):
    if b.exists():assert sha(a)==sha(b);return
    shutil.copyfile(a,b);assert sha(a)==sha(b)
def replace_once(source,old,new):
    assert source.count(old)==1,old
    return source.replace(old,new,1)

def main():
    for name in ['cache_engine.py','integration_helpers.py','median_readout.py']:
        copy(P/name,H/name)
    copy(R/'reproduction/ei_local_evidence_feasibility_20261106/local_response.py',H/'local_response.py')
    copy(R/'reproduction/tmf_relative_ranking_control_20261106/split_locked.json',H/'split_locked.json')
    for split in ['train','val']:
        copy(P/f'verified_download/{split}_baseline_readout.npz',H/f'{split}_baseline_reference.npz')
    p=json.loads((P/'export_protocol.json').read_text())
    p['reference_outputs']='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/ei_oct_centered_median_live_verify_20261104/live_outputs.npz'
    p['scope']='Frozen local-response export; no model changes or optimization. All610/79 baseline, per-view scores, route and CLS must be exact.'
    p['reference_train']=REMOTE+'/train_baseline_reference.npz';p['reference_val']=REMOTE+'/val_baseline_reference.npz'
    p['ProKeR_fitting']=0;p['local_response']='post-final norm, exclude CLS/register/INT, fixed class directions,FP32 means/covariance,28 stored values; order-free,not calibrated patch probabilities'
    put('export_protocol.json',p)
    expected=json.loads((P/'input_manifest.json').read_text())
    expected={k:v for k,v in expected.items() if '/cmsa_' not in k and not k.endswith('/feature_provenance.json')}
    expected[p['reference_outputs']]=sha(R/'reproduction/cmsa_frozen_ei_equivalence_20261105/server24498_payload/reference_live_outputs.npz')
    expected[p['reference_train']]=sha(H/'train_baseline_reference.npz');expected[p['reference_val']]=sha(H/'val_baseline_reference.npz')
    inv=json.loads((R/'reproduction/ei_local_evidence_feasibility_20261106/server_resource_inventory.json').read_text(encoding='utf-8-sig'))
    for row in inv['dependencies']['dependencies']+inv['inventory']['allowed_config_paths']+inv['vendored']['actual_vendored_dependency_files']:
        if row.get('exists') and row.get('sha256'):expected[row['path']]=row['sha256']
    put('input_manifest.json',expected)
    source=(P/'screen.py').read_text()
    source=replace_once(source,'from cache_engine import ReplayEngine,exact','from cache_engine import ReplayEngine,exact\nfrom local_response import summarize_tokens,summarize_record\nimport subprocess')
    source=replace_once(source,"save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='Frozen original baseline only, no ProKeR execution',updates=0))", "save('started.json',dict(pid=os.getpid(),unix=time.time(),scope='Frozen patch-response export only',updates=0))\n jobs=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip();assert not jobs,'GPU occupied; stop without interrupting another process'")
    source=replace_once(source,"paired={s:arr(p['paired_'+s]) for s in ['train','val']};ref=arr(p['reference_outputs'])", "paired={s:arr(p['paired_'+s]) for s in ['train','val']};ref=arr(p['reference_outputs']);baseline={s:arr(p['reference_'+s]) for s in ['train','val']}")
    source=replace_once(source,";views=[];offset=[0];pos=0", ";views=[];offset=[0];pos=0;local_all=[];per_view_local=[];cfp_local=[]")
    source=replace_once(source,"r=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO']);bags=", "grid=[]\n     for key in ['0','1']:\n      bb=model.second_backbones[key].backbone;ph,pw=map(int,bb.patch_embed.patch_size);height,width=map(int,xs[int(key)].shape[-2:]);assert height%ph==0 and width%pw==0;grid.append((height//ph,width//pw));assert grid[-1]==(32,32) and bb.num_register_tokens==4\n     ff=model.second_backbones['0'].fc;of=model.second_backbones['1'].fc\n     fl=summarize_tokens(rows[0]['normF'],ff.weight,ff.bias,grid=grid[0],register_tokens=4,prompt_tokens=1)\n     ol=[summarize_tokens(rr['normO'],of.weight,of.bias,grid=grid[1],register_tokens=4,prompt_tokens=1) for rr in rows]\n     for j,pp in enumerate(paths):\n      valid=torch.stack([ol[k][j] for k in range(len(pp))]);local_all.append(summarize_record(fl[j],valid).cpu().numpy());per_view_local.extend(valid.cpu().numpy());cfp_local.append(fl[j].cpu().numpy())\n     r=engine.pooled(hf,ho,rows[0]['normF'],rows[0]['normO']);bags=")
    source=replace_once(source,"assert all(np.isfinite(result[k]).all()", "for key in result:assert np.array_equal(result[key],baseline[split][key]),'Full baseline reference mismatch:'+key\n    result.update(local_response=np.asarray(local_all,dtype=np.float32),per_view_local_response=np.asarray(per_view_local,dtype=np.float32),CFP_local_response=np.asarray(cfp_local,dtype=np.float32))\n    assert result['local_response'].shape==(len(ids_all),28) and result['per_view_local_response'].shape==(len(views),14)\n    assert np.isfinite(result['local_response']).all()\n    assert all(np.isfinite(result[k]).all()")
    source=source.replace("f'{split}_baseline_readout.npz'", "f'{split}_local_response.npz'")
    source=source.replace('COMPLETED_FROZEN_BASELINE_EXPORT_ONLY','COMPLETED_FROZEN_PATCH_RESPONSE_EXPORT_ONLY').replace("next='STOP; cache export only'","next='STOP; frozen feature extraction complete; candidate probe is separate local CPU task'")
    ast.parse(source)
    with (H/'extract_frozen.py').open('x',encoding='utf-8') as f:f.write(source)
    proto=dict(created=datetime.now(timezone(timedelta(hours=8))).isoformat(),seed=0,
        objective='Conditional incremental category information in frozen patch-response distributions; not confidence-head tuning',
        preserved_model_state=p['original_model_state'],source=expected,
        classification_head_projection='Existing CLS-trained fc directions used descriptively. Not calibrated patch classifier; does not establish lesions.',
        local_features='28 stored numbers: CFP14 + mean of valid OCT14; each14=4 centered class-projection means+10 upper covariance terms; algebraic redundancy documented',
        split='Reuse exact488fit/122internal-development records; disjoint at readout-fit stage only. Frozen upstream trained all610; no OOF or patient independence.',
        validation79='Baseline identity only unless internal gate below passes; no candidate fitting, normalization or selection on79',
        arms={'CLS':dict(inputs=1536,parameters=6148), 'CLS_PATCH_MEAN':dict(inputs=1544,parameters=6180), 'CLS_LOCAL':dict(inputs=1564,parameters=6260), 'CLS_SHUFFLED_LOCAL':dict(inputs=1564,parameters=6260)},
        readout='Frozen original current baseline logits + zero-initialized Linear(features,4). All original parameters remain frozen. Diagnostic only, no integration.',
        normalization='Column mean/std from fit488 only,FP64 stats/FP32 inputs;std<1e-8 uses1. No heldout statistics fitted.',
        shuffled_control='Seed20261106 fixed label-independent record permutation separately inside fit488,holdout122,validation79. No cross-split feature transfers.',
        loss='Class-balanced four-class cross entropy using inverse fit488 class counts, same for all arms; implements existing balanced-class intent without duplicating records',
        optimizer=dict(name='Adam',lr=.001,weight_decay=0.,steps=200,batch='full fit488',seeds=[0],endpoints=[0,200],no_best_selection=True),
        internal_gate=[
            'CLS_LOCAL correct count strictly exceeds frozen baseline,CLS,CLS_PATCH_MEAN,CLS_SHUFFLED_LOCAL on122',
            'CLS_LOCAL MacroF1 strictly exceeds all four references; mAP>=baseline;mS2>=baseline',
            'Every class recall >= frozen baseline on122; report exact counts especially dry support4'
        ],
        dev79_gate='Only if internal gate passes: apply pre-fixed200 endpoints once, no tuning; candidate must exceed70correct,currentmAP/MacroF1; mS2 and all recalls not lower than current baseline to justify further research. No significance/generalization claim.',
        if_internal_fails='Do not compute trained candidate predictions or metrics on79. Save all122 tradeoffs and conclude fixed probe did not establish incremental usefulness.',
        no_search=True,no_extension=True,no_Test=True,no_new_backbone_training=True,
        interpretation='Controls can refute this chosen low-dimensional descriptor/readout; failure cannot prove all patch information useless; success is exploratory conditional evidence only')
    put('probe_protocol.json',proto)
    put('pre_execution_review.json',dict(source='Serial root checked exact current checkpoints, native CLS layouts and frozen export path',logic='Covariance is order-free, not spatial topology. Need CLS+mean and permutation controls; raw variance is not disease evidence.',unsupported='No efficacy, novelty, independent holdout or new lesion labels claimed',scope='Frozen GPU extraction then four isolated CPU linear diagnostic heads200 each only after export passes',no_subagents=True))
    names=['cache_engine.py','integration_helpers.py','median_readout.py','local_response.py','extract_frozen.py','export_protocol.json','input_manifest.json','train_baseline_reference.npz','val_baseline_reference.npz']
    put('payload_SHA256.json',{n:sha(H/n) for n in names})
    print(json.dumps(dict(prepared=True,files=names,remote=REMOTE,probe_parameters={k:v['parameters'] for k,v in proto['arms'].items()})))

if __name__=='__main__':main()
