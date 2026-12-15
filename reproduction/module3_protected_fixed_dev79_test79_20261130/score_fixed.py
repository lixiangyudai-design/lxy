"""Evaluate the locked protection rule on the original MMC-AMD dev and Test rosters."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT/'ei_m3_confirmed_flip_mixed119_20261123'
M2 = ROOT/'module2_scores_only_formal_Test_20261128'
PROTECTED = ROOT/'module3_preserve_module2_commits_20261129'
CONFIRMATION = ROOT/'ei_m3_confirmed_flip_independent_readiness_20261123'
HOLD = ROOT/'ei_m3_flip_only_holdout122_20261123'
sys.path[:0] = [str(p) for p in (OLD,M2,PROTECTED,CONFIRMATION,HOLD,ROOT/'ei_dsmil_patch_interface_20261108')]
from evaluate import verify_sources, candidate, original
from frozen_writeback import confirm_oct_flip
from protected_writeback import guarded_writeback
from score import metrics
from scores_readout import Module2ScoreReadout

input_hashes = {}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def checked(path, digest=None):
    h = sha(path)
    if digest is not None:
        assert h == digest, str(path)
    input_hashes[str(path.relative_to(ROOT.parent))] = h
    return path

def read(path, digest=None):
    return json.loads(checked(path,digest).read_text(encoding='utf-8-sig'))

def arrays(path, digest):
    with np.load(checked(path,digest),allow_pickle=False) as z:
        return dict(z)

def write_csv(path, entries):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,entries[0])
        writer.writeheader()
        writer.writerows(entries)

def run():
    ancestor, parameters = verify_sources()
    old_plan = read(OLD/'protocol.json')
    dev_plan = read(HERE/'dev_export_protocol.json')
    module2_plan = read(M2/'locked_protocol.json')
    guard_receipt = read(PROTECTED/'protection_receipt.json')
    checked(PROTECTED/'locked_protocol.json',guard_receipt['protocol_sha256'])
    checked(PROTECTED/'protected_writeback.py',guard_receipt['rule_sha256'])
    checked(ROOT/'ei_m3_spatial_evidence_matched_20261123/fit.py',ancestor['feature_code_sha256'])
    checked(ROOT/'ei_m3_spatial_evidence_matched_20261123/fit_sealed.json',ancestor['fit_sealed_sha256'])
    checked(ROOT/'ei_m3_pcv_ranking_attribution_20261123/outcome.json',ancestor['calibration_ranking_receipt_sha256'])
    checked(HOLD/'evaluate.py',old_plan['source_SHA256']['reproduction/'+HOLD.name+'/evaluate.py'])
    checked(CONFIRMATION/'frozen_writeback.py',old_plan['source_SHA256']['reproduction/'+CONFIRMATION.name+'/frozen_writeback.py'])
    checked(OLD/'score.py')
    checked(ROOT/'ei_formal_Test_fixed8_20261116/single_label_metrics.py')
    checked(ROOT/'ei_correction_calibration_protocol_20261118/split_execution.json',ancestor['split_sha256'])
    assert old_plan['frozen_ancestors'] == dev_plan['frozen_ancestors'] == ancestor
    aliases = {'checkpoint_sha256':'ei_checkpoint_sha256','adapter_sha256':'adapter_checkpoint_sha256',
               'frozen_state_SHA256':'frozen_model_state_sha256'}
    assert all(module2_plan[k.lower()]==ancestor[v] for k,v in aliases.items())
    assert module2_plan['split_sha256']==ancestor['split_sha256']
    checked(M2/'scores_readout.py',module2_plan['readout_sha256'])
    guard = Module2ScoreReadout(checked(M2/'fixed_heads.json',module2_plan['fixed_head_sha256'])).eval()
    assert not list(guard.parameters())
    module2_caches = M2/'verified_remote'
    m2_receipt = read(module2_caches/'completed.json')
    assert m2_receipt['state']=='COMPLETE_FIXED_FORMAL_TEST' and m2_receipt['official_test_read']
    assert m2_receipt['train_updates']==0 and m2_receipt['records']==79
    assert m2_receipt['source_state_unchanged']==ancestor['frozen_model_state_sha256']
    assert m2_receipt['protocol_SHA256']==sha(M2/'locked_protocol.json')
    official = arrays(module2_caches/'formal_test_paired_outputs.npz',m2_receipt['output_SHA256'])
    previous_module3 = arrays(OLD/'mixed119_outputs.npz',
        next(line.split()[0] for line in (OLD/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines()
             if line.split() and line.split()[-1].replace('\\','/').endswith('mixed119_outputs.npz')))
    exports = []
    for name, run_dir, plan, role, receipt_name in (
        ('development79',HERE,dev_plan,'mmc-amd_val','dev_export_complete.json'),
        ('formal_test79',OLD,old_plan,'test79','export_complete.json'),
    ):
        folder=run_dir/'server_results'
        receipt=read(folder/receipt_name)
        assert receipt['state']=='COMPLETE' and receipt['optimizer_updates']==0
        assert receipt['roles_read']==plan['cohort_order'] and receipt['authorized_test_read']==(name=='formal_test79')
        assert receipt['protocol_SHA256']==sha(run_dir/('dev_export_protocol.json' if run_dir==HERE else 'protocol.json'))
        assert all(receipt[k]==ancestor[v] for k,v in aliases.items())
        ann=plan['roles'][role]
        tsv=checked(run_dir/ann['path'],ann['sha256'])
        official_name='mmc-amd_val' if name=='development79' else 'mmc-amd_test'
        official_annotation=ROOT.parent/'datasplit'/official_name/'anno.txt'
        if official_annotation.is_file():
            checked(official_annotation,ann['sha256'])
        records=[r.rsplit('\t',1) for r in tsv.read_text(encoding='utf-8-sig').splitlines() if r.strip()]
        ref=receipt['exports'][role]
        assert ref['annotation_SHA256']==ann['sha256'] and ref['records']==ann['N']==79
        bag=arrays(folder/ref['path'],ref['sha256'])
        assert bag['ids'].tolist()==[i for i,y in records] and len(set(bag['ids']))==79
        assert [original.CLASS_NAMES[y] for y in bag['labels']]==[y for i,y in records]
        assert all(np.isfinite(bag[k]).all() for k in ('EI','f','o','g','base','slice_scores','maps'))
        assert np.array_equal(np.diff(bag['offsets']),bag['counts'])
        assert len(bag['maps'])==len(bag['slice_scores'])==ref['slices']
        old_module2 = bag['base']
        assert np.array_equal((np.stack((bag['f'],bag['o']),1)*bag['g'][:,:,None]).sum(1),old_module2)
        tensor = torch.from_numpy
        scores = [tensor(bag['slice_scores'][i:j]) for i,j in zip(bag['offsets'][:-1],bag['offsets'][1:])]
        with torch.inference_mode():
            m2_logits,trace = guard.from_corrected(tensor(bag['f']),tensor(bag['o']),scores,tensor(bag['g']),diagnostics=True)
        revised = m2_logits.numpy()
        committed = trace['committed'].numpy()
        assert np.array_equal(trace['original'].numpy(),old_module2)
        assert np.array_equal(old_module2.argmax(1)!=revised.argmax(1),committed)
        assert np.array_equal(old_module2[~committed],revised[~committed])
        if name=='formal_test79':
            for a,b in (('ids','ids'),('labels','labels'),('counts','counts'),('baseline_logits','base')):
                assert np.array_equal(official[a],bag[b]),a
            assert np.array_equal(official['candidate_logits'],revised)
            assert np.array_equal(official['committed'],committed)
            assert np.array_equal(official['proposed'],trace['proposed'].numpy())
            assert np.array_equal(previous_module3['ids'][:79],bag['ids'])
            old_proposal,*_ = candidate(bag,old_module2,parameters)
            old_final,old_accept = confirm_oct_flip(old_module2,old_proposal['flip_only'],bag['slice_scores'],bag['offsets'])
            assert np.array_equal(previous_module3['confirmed_flip'][:79],old_final)
            assert np.array_equal(previous_module3['accepted'][:79],old_accept)
        proposals,_,_,_ = candidate(bag,revised,parameters)
        proposed = proposals['flip_only']
        _,accepted = confirm_oct_flip(revised,proposed,bag['slice_scores'],bag['offsets'])
        protected,applied = guarded_writeback(revised,proposed,accepted,committed)
        assert np.array_equal(protected[~applied],revised[~applied])
        assert np.array_equal(applied,protected.argmax(1)!=revised.argmax(1))
        exports.append((name,bag,revised,protected,committed,accepted,applied,proposed,receipt))

    assert set(exports[0][1]['ids']).isdisjoint(exports[1][1]['ids'])
    overall, by_class, rows, cohorts = [], [], [], {}
    for name,bag,revised,protected,committed,accepted,applied,proposed,receipt in exports:
        truth=bag['labels']
        base=bag['EI']
        conditions={'original_EI_same_chain':base,'revised_module2':revised,'revised_module2_protected_module3':protected}
        for condition,scores in conditions.items():
            value, classes = metrics(condition,name,bag,scores,base,revised)
            overall.append(value)
            by_class.extend(classes)
        for i,rid in enumerate(bag['ids']):
            row=dict(split=name,record_id=rid,true_class=original.CLASS_NAMES[truth[i]],
                     OCT_count=int(bag['counts'][i]),module2_committed=bool(committed[i]),
                     module3_proposed=bool(proposed[i].argmax()!=revised[i].argmax()),
                     module3_confirmed=bool(accepted[i]),module3_applied=bool(applied[i]),
                     corrected_vs_module2=bool(revised[i].argmax()!=truth[i] and protected[i].argmax()==truth[i]),
                     new_error_vs_module2=bool(revised[i].argmax()==truth[i] and protected[i].argmax()!=truth[i]))
            for condition,z in conditions.items():
                row[condition+'_pred']=original.CLASS_NAMES[z[i].argmax()]
                row.update({condition+'_'+cl+'_logit':float(z[i,j]) for j,cl in enumerate(original.CLASS_NAMES)})
            rows.append(row)
        cohorts[name] = dict(N=len(truth),module2_committed=int(committed.sum()),module3_confirmed=int(accepted.sum()),
                             module3_vetoed=int((accepted&committed).sum()),module3_applied=int(applied.sum()),
                             export_seconds=receipt['seconds'])
    write_csv(HERE/'overall_metrics.csv',overall)
    write_csv(HERE/'per_class_metrics.csv',by_class)
    write_csv(HERE/'per_record.csv',rows)
    with (HERE/'evaluation_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(dict(cohorts=cohorts,source_weights=ancestor,source_hashes=input_hashes,
                       official_module2_Test_bitwise_replay=True,old_module3_Test_bitwise_replay=True,
                       new_Test_forwards=0,development_inference_only=True,optimization_updates=0,
                       patient_independence='UNKNOWN',previously_used_cohorts=True,
                       results=overall),f,indent=2)
    for row in overall:
        print(row)
    print(cohorts)

if __name__ == '__main__':
    run()

