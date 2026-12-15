"""Score the 119 once from exact frozen roster and unmodified candidate weights."""
from pathlib import Path
import sys
import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
REPRO=HERE.parent
HOLD=REPRO/'ei_m3_flip_only_holdout122_20261123'
FROZEN=REPRO/'ei_m3_confirmed_flip_independent_readiness_20261123'
PATCH=REPRO/'ei_m3_spatial_evidence_matched_20261123'
sys.path.insert(0,str(HOLD))
sys.path.insert(0,str(FROZEN))
import evaluate as old
from frozen_writeback import confirm_oct_flip
from sklearn.metrics import cohen_kappa_score

fx=old.original


def metrics(name,label,d,z,baseline,same_chain):
    y=d['labels']
    e=fx.evaluate(z,y)['metrics']['softmax']
    pred=z.argmax(1)
    good=pred==y
    orig=baseline.argmax(1)==y
    parent=same_chain.argmax(1)==y
    prob=fx.softmax(z.astype(float),axis=1)
    # Identical fixed fifteen equal-width confidence bins as earlier pooled summary.
    conf=prob.max(1)
    edges=np.linspace(0,1,16)
    index=np.clip(np.searchsorted(edges,conf,side='left')-1,0,14)
    ece=sum(float((index==i).mean())*abs(float(good[index==i].mean())-float(conf[index==i].mean()))
            for i in range(15) if (index==i).any())
    row=dict(split=label,condition=name,N=len(y),correct=int(good.sum()),
             **{k:e[k] for k in ('accuracy','Precision','Recall','F1','mAP','mAUC','mS2')},
             macro_specificity=float(np.mean(e['specificity'])),Kappa=float(cohen_kappa_score(y,pred)),ECE_15=ece,
             repaired_vs_EI=int((~orig&good).sum()),new_errors_vs_EI=int((orig&~good).sum()),
             repaired_vs_M2=int((~parent&good).sum()),new_errors_vs_M2=int((parent&~good).sum()))
    classes=[]
    for k,cl in enumerate(fx.CLASS_NAMES):
        mask=y==k
        classes.append(dict(split=label,condition=name,class_name=cl,N=int(mask.sum()),correct=int((mask&good).sum()),
            Precision=e['class_precision'][k],Recall=e['recall'][k],F1=e['class_F1'][k],AP=e['class_AP'][k],
            AUC=e['class_AUC'][k],specificity=e['specificity'][k],S2=e['class_S2'][k],
            repaired_vs_M2=int((mask&~parent&good).sum()),new_errors_vs_M2=int((mask&parent&~good).sum()),
            confusion_row=str(e['confusion_matrix'][k])))
    return row,classes


def main():
    plan=fx.read(HERE/'protocol.json')
    assert plan['status']=='SEALED_BEFORE_FORWARDS' and plan['no_fit']
    lock,par=old.verify_sources()
    assert lock==plan['frozen_ancestors']
    assert fx.sha(FROZEN/'frozen_writeback.py')==plan['source_SHA256'][
        'reproduction/'+FROZEN.name+'/frozen_writeback.py']
    r=fx.read(HERE/'server_results/export_complete.json')
    assert r['protocol_SHA256']==fx.sha(HERE/'protocol.json')
    assert r['optimizer_updates']==0 and r['roles_read']==plan['cohort_order'] and r['authorized_test_read']
    for a,b in [('frozen_state_SHA256','frozen_model_state_sha256'),
                ('checkpoint_sha256','ei_checkpoint_sha256'),('adapter_sha256','adapter_checkpoint_sha256')]:
        assert r[a]==lock[b]
    outcomes={}
    for role,spec in plan['roles'].items():
        ann=HERE/spec['path']
        assert fx.sha(ann)==spec['sha256']==r['exports'][role]['annotation_SHA256']
        reference=[ln.rsplit('\t',1) for ln in ann.read_text(encoding='utf-8-sig').splitlines() if ln.strip()]
        rec=r['exports'][role]
        d=fx.arrays(HERE/'server_results'/rec['path'],rec['sha256'])
        assert len(d['ids'])==len(set(d['ids']))==spec['N']
        assert d['ids'].tolist()==[i for i,_ in reference]
        assert [fx.CLASS_NAMES[i] for i in d['labels']]==[y for _,y in reference]
        assert np.array_equal((np.stack((d['f'],d['o']),1)*d['g'][:,:,None]).sum(1),d['base'])
        branches,delta,active,blocked=old.candidate(d,d['base'],par)
        confirmed,accepted=confirm_oct_flip(d['base'],branches['flip_only'],d['slice_scores'],d['offsets'])
        z=dict(EI=d['EI'],EI_MSRA=d['EI_MSRA'],EI_MSRA_M2=d['base'],flip_only=branches['flip_only'],confirmed_flip=confirmed)
        assert list(z)==plan['variants'] and np.array_equal(confirmed[~accepted],d['base'][~accepted])
        outcomes[role]=dict(ids=d['ids'],labels=d['labels'],oct_counts=d['counts'],accepted=accepted,
                            residual=delta,active=active,blocked=blocked,**z)
    assert not set(outcomes['test79']['ids'])&set(outcomes['dev40']['ids'])
    outcomes['mixed119']={k:np.concatenate([outcomes[role][k] for role in plan['cohort_order']]) for k in outcomes['test79']}
    assert len(outcomes['mixed119']['ids'])==119
    overall,classes,per_record=[],[],[]
    for role,d in outcomes.items():
        for name in plan['variants']:
            scores,cs=metrics(name,role,d,d[name],d['EI'],d['EI_MSRA_M2'])
            overall.append(scores)
            classes.extend(cs)
        if role=='mixed119':
            continue
        y=d['labels']
        probs={name:fx.softmax(d[name].astype(float),axis=1) for name in plan['variants']}
        for i,rid in enumerate(d['ids']):
            row=dict(split=role,record_id=rid,true_class=fx.CLASS_NAMES[y[i]],oct_count=int(d['oct_counts'][i]),
                proposed_flip=bool(d['flip_only'][i].argmax()!=d['EI_MSRA_M2'][i].argmax()),
                accepted=bool(d['accepted'][i]),patch_residual=float(d['residual'][i]))
            for name in plan['variants']:
                row[name+'_pred']=fx.CLASS_NAMES[d[name][i].argmax()]
                for j,cl in enumerate(fx.CLASS_NAMES):
                    row[name+'_'+cl+'_logit']=float(d[name][i,j])
                    row[name+'_'+cl+'_prob']=float(probs[name][i,j])
            per_record.append(row)
    fx.csvdump(HERE/'all_metrics.csv',overall)
    fx.csvdump(HERE/'per_class_metrics.csv',classes)
    fx.csvdump(HERE/'per_record.csv',per_record)
    changes=[row for row in per_record if row['proposed_flip']]
    if changes:fx.csvdump(HERE/'proposed_and_confirmed_flips.csv',changes)
    with (HERE/'mixed119_outputs.npz').open('xb') as stream:np.savez_compressed(stream,**outcomes['mixed119'])
    verified=dict(official_test_included_by_user_request=True,patient_independence='UNKNOWN',fit_count=0,
        evaluated_counts={r:len(d['ids']) for r,d in outcomes.items()},total_export_seconds=r['seconds'],
        metrics=overall,
        total_proposed=int(sum(x['proposed_flip'] for x in per_record)),total_adopted=int(sum(x['accepted'] for x in per_record)),
        primary_comparison='confirmed_flip versus EI_MSRA_M2 using same 390-chain and cohort; earlier 119 used another checkpoint',
        confirmed_has_been_scored_on_newest_fixed_cohort=True)
    fx.write(HERE/'outcome.json',verified)
    for row in overall:
        print(row)


if __name__=='__main__':
    main()

