"""Saved-log and terminal-margin arithmetic only, no new model calculation."""
from pathlib import Path
import json,numpy as np
P=Path(__file__).resolve().parent;O=P/'run'
with (O/'training_steps.jsonl').open(encoding='utf-8') as f:rows=[json.loads(s) for s in f]
summary={}
for name in ['A_MEAN_CE','B_COMMON_DIRECTION','C_COMMON_DIRECTION_PROTECTED']:
    ar=[r for r in rows if r['arm']==name]
    with np.load(O/name/'fit488_predictions.npz',allow_pickle=False) as z:
        y=z['labels'];base=z['baseline_logits'];end=z['terminal_logits'];ids=z['record_ids'];keep=base.argmax(1)==y
        competitors=end.copy();competitors[np.arange(len(y)),y]=-np.inf
        margin=end[np.arange(len(y)),y]-competitors.max(1)
        pi=np.where(keep)[0];i=pi[margin[keep].argmin()]
        summary[name]=dict(stop_log=ar[-1],min_protected_true_vs_competitor_margin=float(margin[i]),limiting_record_id=str(ids[i]),limiting_true_class=int(y[i]),strongest_competitor=int(competitors[i].argmax()),accepted_backtracking_trials_total=sum(r['backtracking_trials'] for r in ar if 'accepted_update' in r))
with (O/'terminal_stopping_diagnostics.json').open('x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False,indent=2))
