"""Freeze the already studied 69/79 rule before accessing any Test labels."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from frozen_selector import decision, select

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/'msra_parallel_oct_evidence_20261128'))
import probe_oct_evidence as old


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name,value):
    with (HERE/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    manifest={}
    rt,vt=old.load_pair('train',manifest)
    rd,vd=old.load_pair('val',manifest)
    fit=old.prepare(rt,vt)
    val=old.prepare(rd,vd)
    split=old.read(old.SPLIT)
    isi=np.flatnonzero(np.isin(rt['ids'][fit['idx']],split['fit_ids']))
    assert len(isi)==190
    manifest[old.SPLIT.relative_to(R).as_posix()]=sha(old.SPLIT)
    pca=PCA(n_components=16,svd_solver='randomized',random_state=0)
    x=np.column_stack([fit['scores'][isi],pca.fit_transform(fit['extra_global'][isi])])
    scaler=StandardScaler().fit(x)
    model=LogisticRegression(C=1.0,class_weight='balanced',max_iter=1000,solver='lbfgs')
    model.fit(scaler.transform(x),rt['labels'][fit['idx']][isi]==3)
    coeff=dict(components=pca.components_,pca_mean=pca.mean_,scaler_mean=scaler.mean_,
               scaler_scale=scaler.scale_,weight=model.coef_[0],bias=model.intercept_[0])
    raw_path=old.MATCHED/'validation_step0147.npz'
    rank=old.source(raw_path,manifest,old.read(old.MATCHED/'download_SHA256.json')['CE_SUPCON/validation_step0147.npz'])
    base=vd['single_logits'];alt=rank['single'];y=vd['labels']
    assert all(np.array_equal(rank[k],vd[k]) for k in ('ids','labels','counts'))
    original_signed=old.scores_for(fit,val,isi,'extra_global',rt['labels'])
    reproduction=decision(coeff,val['scores'],val['extra_global'])
    assert np.allclose(original_signed,reproduction,atol=1e-8,rtol=0)
    a=old.evaluate_selector(base.argmax(1),alt.argmax(1),y,val['idx'],original_signed)
    assert a['correct']==69 and a['corrected']==3 and a['harmed']==1
    out,eligible,switch,scores=select(coeff,base,alt,rd['native_per_view_OCT_logits'],rd['OCT_regions'],rd['counts'],rd['offsets'])
    target=y>=2
    old_mask=np.zeros(len(y),bool)
    i=val['idx'];old_mask[i]=(base[i].argmax(1)==2)&(alt[i].argmax(1)==3)&(original_signed>0)
    assert np.array_equal(old_mask[target],switch[target])
    assert (out.argmax(1)==y).sum()==69
    assert ((base.argmax(1)!=y)&(out.argmax(1)==y)).sum()==3
    assert ((base.argmax(1)==y)&(out.argmax(1)!=y)).sum()==1
    with (HERE/'coefficients.npz').open('xb') as f:np.savez(f,**coeff)
    with (HERE/'dev_reference.npz').open('xb') as f:
        np.savez_compressed(f,ids=vd['ids'],labels=y,counts=vd['counts'],offsets=vd['offsets'],
             single=base,rank=alt,OCT_regions=rd['OCT_regions'],
             per_view=rd['native_per_view_OCT_logits'],selector=out,switched=switch,eligible=eligible)
    historical=R/'ei_formal_Test_fixed8_20261116'
    prior=old.read(historical/'protocol.json')
    pins=old.read(historical/'source_pins.json')
    arm=old.MATCHED/'endpoint147_adapter.pt'
    adapter_hash=sha(arm)
    assert adapter_hash==old.read(old.MATCHED/'completed.json')['checkpoint_sha256']
    protocol=dict(
        status='LOCKED_BEFORE_NEW_TEST_ACCESS',track='Previously used formal MMC-AMD Test; one paired evaluation',
        candidate='Fixed extra OCT global descriptor selector',historical_input_SHA256=manifest,
        features='Same four scores/count and extra-only OCT Patch global mean; PCA 16',
        eligible='Counts>=2 and original PCV and alternative wet_amd by model predictions only',
        decision='Score>0 uses alternative four logits, otherwise uses original four logits',
        primary=['per-record classification accuracy','PCV to wet count','wet to PCV count'],
        comparison=['frozen original MSRA single','same two weights with fixed selector'],
        selection_labels_used=False, no_Test_fitting=True, no_Test_threshold_search=True,
        pair_subgroup_unchanged_on_dev=True,dev_original_true_pair_diagnostic=a,
        dev_full_label_free=dict(n=79,correct=69,corrected=3,harmed=1,
          eligible=int(eligible.sum()),switch=int(switch.sum()),
          nonpair_decisions_different_vs_old=int((old_mask!=switch).sum())),
        rank_adapter_SHA256=adapter_hash,annotation_SHA256=prior['expected_annotation_SHA256'],
        base_checkpoint_SHA256=pins['base_checkpoint_SHA256'],adapter_SHA256=pins['adapter_SHA256'],
        code_SHA256=pins['code_SHA256'],
        inputs_SHA256={n:sha(HERE/n) for n in ('coefficients.npz','dev_reference.npz','frozen_selector.py')})
    save('test_protocol.json',protocol)
    print(json.dumps(protocol['dev_full_label_free'],ensure_ascii=False))


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
