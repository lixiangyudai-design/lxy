from pathlib import Path
import hashlib
import json
import sys
import numpy as np

here=Path(sys.argv[1])
r=here.parent
m1=r/'msra_extra_oct_selector_formal_20261128'
sys.path.insert(0,str(m1))
from frozen_selector import features, decision

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p,digest):
    assert sha(p)==digest,p
    with np.load(p,allow_pickle=False) as z:
        return dict(z)

source=m1/'test_protocol.json'
plan=json.loads(source.read_text(encoding='utf-8-sig'))
train='ei_current_three_module_ablation_sdpa_fixed_20261116/verified_download/MSRA_ON_train610.npz'
raw='ei_raw_patch_region_probe_20261108/verified_download/train_raw_regions.npz'
t=load(r/train,plan['historical_input_SHA256'][train])
v=load(r/raw,plan['historical_input_SHA256'][raw])
c=load(m1/'coefficients.npz',plan['inputs_SHA256']['coefficients.npz'])
assert all(np.array_equal(t[k],v[k]) for k in ('ids','labels','counts','offsets','native_per_view_OCT_logits'))
assert len(t['ids'])==len(set(t['ids']))==610
i,s,g=features(t['single_logits'],t['native_per_view_OCT_logits'],v['OCT_regions'],t['counts'],t['offsets'])
need=i[(t['counts'][i]==2)&(t['single_logits'][i].argmax(1)==2)&(decision(c,s,g)>0)]
assert len(need)==9
dev_dir=r/'ei_improved_three_module_factorial_20261130/verified_remote'
dev_sha=json.loads((dev_dir/'completed.json').read_text())['exports']['development79']['SHA256']
assert sha(dev_dir/'development79.npz')==dev_sha
p=dict(variant='One Diff-01 pilot with an intercept and two standardized inputs',
       reference='Improved Module 1 plus original mean and centered-median Module 2. Legacy head off.',
       alternative='Return whole predictions of improved Module 1 only when predicted net gain is strictly positive.',
       application='Exactly two OCT slices. One predicts PCV and the other wet AMD. Whole-case reference and alternative disagree between those classes.',
       target='1[Module 1 correct] - 1[Module 2 aggregate correct]',
       features=['softmax maximum Module 1 minus softmax maximum Module 2',
                 'CFP logit of Module 1 predicted class minus CFP logit of aggregate predicted class'],
       fit='Train-only StandardScaler then Ridge with intercept fixed alpha=1. No tuning. Evaluate original dev79 once.',
       report='Leave-one-record-out of head as a fit diagnostic. Upstream EI saw these records.',
       test_read=False, n_train_unique=610, input_sha256s={train:sha(r/train),raw:sha(r/raw),
          'module1_protocol':sha(source),'module1_coefficients':sha(m1/'coefficients.npz'),
          'dev79':dev_sha},
       rank_pending=[dict(train_index=int(k),id=str(t['ids'][k])) for k in need])
(here/'protocol.json').write_text(json.dumps(p,indent=2),encoding='utf-8')
print('Locked rank candidates',len(need),'original batches',len(set(need//8)))

