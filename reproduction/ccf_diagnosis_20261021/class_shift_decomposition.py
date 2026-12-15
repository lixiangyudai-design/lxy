"""Descriptive validation-mean decomposition. Not a deployable calibration fit."""
from pathlib import Path
import json,numpy as np
from analyze_saved_outputs import SRC,score_stats

OUT=Path(__file__).resolve().parent
base=np.load(SRC/'screen/validation_step0000.npz',allow_pickle=False)
b=base['scores'].astype(np.float64);y=base['labels'];p0=b.argmax(1)
result={'scope':'Arithmetic decomposition using validation-set means. No parameter training, model replay or claimed deployable remedy.',
        'validation_means_not_allowed_for_deployed_calibration':True,'no_test':True,'points':[]}
for step in [147,1470]:
    z=np.load(SRC/f'screen/validation_step{step:04d}.npz',allow_pickle=False)
    s=z['scores'].astype(np.float64);d=s-b;dc=d-d.mean(1,keepdims=True)
    mu=dc.mean(0,keepdims=True);epsilon=dc-mu
    assert np.allclose(np.mean(dc**2),np.mean(mu**2)+np.mean(epsilon**2),atol=1e-14)
    only_shift=b+mu
    # Subtract only a fixed per-class constant. Retain per-case common logit
    # offsets: those leave argmax unchanged but can affect raw-logit AP rankings.
    only_case=s-mu
    full=score_stats(s,y);global_metrics=score_stats(only_shift,y);case_metrics=score_stats(only_case,y)
    assert abs(global_metrics['mAP']-score_stats(b,y)['mAP'])<1e-12
    assert abs(global_metrics['mAUC']-score_stats(b,y)['mAUC'])<1e-12
    assert abs(case_metrics['mAP']-full['mAP'])<1e-12
    assert abs(case_metrics['mAUC']-full['mAUC'])<1e-12
    result['points'].append({'iteration':step,'mean_class_shift':mu[0].tolist(),
        'case_independent_shift_energy_fraction':float(np.mean(mu**2)/np.mean(dc**2)),
        'full_saved_output_metrics':full,'global_shift_only_metrics':global_metrics,
        'sample_varying_part_only_metrics':case_metrics,
        'global_shift_only_predictions_equal_full_count':int((only_shift.argmax(1)==s.argmax(1)).sum()),
        'sample_varying_part_flips_vs_baseline':int((only_case.argmax(1)!=p0).sum())})
(OUT/'class_shift_decomposition.json').write_text(json.dumps(result,indent=2),encoding='utf8')
print(json.dumps(result))
