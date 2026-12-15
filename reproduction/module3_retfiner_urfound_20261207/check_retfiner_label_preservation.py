"""Check fixed RetFiner ranking refinements under a strict baseline-label guard."""

import numpy as np

from calibrate_for_corrections import read_csv
from evaluate_validation import CLASSES, HERE, SEVEN, common, csv_write, digest, write_json


def main():
    for filename, sha in {
        'roi_confirmation_final_scores.csv': 'ce40155f00710c35ba2f6a42f91e7f86cd6f6e4090feBD21242f368609b4f6b4',
        'confidence_veto_scores.csv': 'a6e91396b6c6e117a373d32f374ccc6ff845ad9025b3f0a5ccb2eb8c081faa81',
        'roi_confirmation_metrics.csv': '32899619dec1f808b60d356c396f8108ed80e68c77efb567ee0be69235a6dfcb',
    }.items():
        common.pin(HERE / filename, sha.lower())
    write_json('label_preservation_protocol.json', dict(rule='Retain the final RetFiner + region scores where their top class matches M1/M2. Otherwise restore all four M1/M2 logits exactly.',
        scope=['historical122', 'current_development79'], formal_test_access=False, fitted_parameters=0,
        reason='Preserve accuracy and macro precision exactly. Independently measure any retained ranking benefit.'))
    baseline = read_csv('confidence_veto_scores.csv')
    candidate = read_csv('roi_confirmation_final_scores.csv')
    prior = {(row['cohort'],row['arm']):row for row in read_csv('roi_confirmation_metrics.csv')}
    metrics, output = [], []
    for role, expected in [('historical122', 122),('current_development79',79)]:
        reference = [row for row in baseline if row['cohort'] == role]
        final = [row for row in candidate if row['cohort'] == role]
        assert len(reference) == len(final) == len({row['record_id'] for row in reference}) == expected
        assert [(row['record_id'],row['truth']) for row in reference] == [(row['record_id'],row['truth']) for row in final]
        y = np.array([CLASSES.index(row['truth']) for row in reference])
        base = np.array([[float(row[f'M1_M2_{c}']) for c in CLASSES] for row in reference])
        region = np.array([[float(row[c]) for c in CLASSES] for row in final])
        changed_label = base.argmax(1) != region.argmax(1)
        guarded = np.where(changed_label[:,None],base,region)
        np.testing.assert_array_equal(base.argmax(1),guarded.argmax(1))
        for arm, scores in [('M1_M2',base),('region_confirmation',region),('label_preservation',guarded)]:
            summary,_,_=common.outcomes(role,'110',scores,y,base)
            reference_arm = 'M1_M2' if arm == 'label_preservation' else arm
            keys = SEVEN if arm != 'label_preservation' else ('Accuracy','Macro_Precision','Macro_Recall','Macro_F1','mS2')
            assert all(abs(summary[k]-float(prior[(role,reference_arm)][k]))<1e-12 for k in keys)
            metrics.append(dict(cohort=role,arm=arm,**{k:summary[k] for k in ('N','correct',*SEVEN)},
                corrected=summary['repaired_vs_EI'],harmed=summary['new_errors_vs_EI'],
                retracted_flips=int(changed_label.sum()) if arm == 'label_preservation' else 0))
        output.extend(dict(cohort=role,record_id=row['record_id'],truth=row['truth'],retracted=bool(changed_label[i]),
            **{f'{arm}_{cls}':float(values[i,k]) for arm,values in [('M1_M2',base),('region_confirmation',region),('label_preservation',guarded)]
               for k,cls in enumerate(CLASSES)}) for i,row in enumerate(reference))
    csv_write('label_preservation_metrics.csv',metrics)
    csv_write('label_preservation_scores.csv',output)
    write_json('label_preservation_receipt.json',dict(test_access=False,model_forward=False,parameter_updates=0,
        original_predictions_preserved_on_all_201_records=True,input_sha256=common.HASHES,
        output_sha256=digest(HERE/'label_preservation_scores.csv')))


if __name__ == '__main__':
    main()
