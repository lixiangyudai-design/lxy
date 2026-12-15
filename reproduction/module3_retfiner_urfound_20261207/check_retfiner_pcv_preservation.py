"""Exploratory fixed protection of PCV-to-wet flips, using no formal Test arrays."""

import numpy as np

from calibrate_for_corrections import read_csv
from evaluate_validation import CLASSES, HERE, SEVEN, common, csv_write, write_json
from retfiner_slice_consistency import load_inputs, prepare


def main():
    write_json('pcv_preservation_protocol.json', dict(rule='Restore all four baseline logits when the final regional variant would change the original PCV label to wet AMD. Retain regional variant elsewhere.',
        no_threshold_or_parameter_fitting=True, motivation='Failure mode identified in an earlier formal Test report. This is a follow-up exploratory rule on non-Test cohorts, with no fresh evaluation asserted.',
        cohorts=['calibration97','historical122','current_development79'], new_formal_test_access=False))
    groups, pack, boxes, weight = load_inputs()
    known = {(r['cohort'],r['arm']): r for r in read_csv('slice_consistency_metrics.csv')}
    metrics, changes = [], []
    for group in groups:
        tag, ids, base, _, y, _, region, _ = prepare(group, pack, boxes, weight)
        original, proposed = base.argmax(1), region.argmax(1)
        veto = (original==2) & (proposed==3)
        final = np.where(veto[:,None],base,region)
        np.testing.assert_array_equal(final[~veto],region[~veto])
        np.testing.assert_array_equal(final[veto],base[veto])
        for name,scores in [('M1_M2',base),('original_region',region),('protect_pcv_to_wet',final)]:
            values,_,_=common.outcomes(tag,'110',scores,y,base)
            if name!='protect_pcv_to_wet':
                assert all(abs(values[k]-float(known[(tag,name)][k]))<1e-12 for k in SEVEN)
            metrics.append(dict(cohort=tag,arm=name,**{k:values[k] for k in ('N','correct',*SEVEN,'PCV_recall','wet_recall')},
                corrected=values['repaired_vs_EI'],harmed=values['new_errors_vs_EI'],
                restored_correct_pcv=int((veto & (y==2)).sum()) if name=='protect_pcv_to_wet' else 0,
                blocked_real_wet_repairs=int((veto & (y==3)).sum()) if name=='protect_pcv_to_wet' else 0))
        changes.extend(dict(cohort=tag,record_id=ids[i],truth=CLASSES[y[i]],would_repair=bool(y[i]==3),would_harm=bool(y[i]==2))
                       for i in np.flatnonzero(veto))
    csv_write('pcv_preservation_metrics.csv',metrics)
    csv_write('pcv_preservation_changes.csv',changes)
    write_json('pcv_preservation_receipt.json',dict(new_model_forward=False,new_formal_test_access=False,parameter_updates=0,inputs=common.HASHES))


if __name__ == '__main__':
    main()
