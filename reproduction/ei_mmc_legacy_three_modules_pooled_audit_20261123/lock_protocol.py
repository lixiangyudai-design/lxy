from pathlib import Path
import hashlib,json
from collections import Counter
H=Path(__file__).resolve().parent
P=H.parents[1]
old=H.parent/'ei_formal_Test_fixed8_20261116'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,x):
 with (H/name).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False)
cfg=json.loads((old/'protocol.json').read_text(encoding='utf-8-sig'))
D=P/'datasplit'/'mmc-amd_val'/'anno.txt'
assert sha(D)==cfg['expected_annotation_SHA256']['val']
classes=cfg['class_order']; rows=[x.rsplit('\t',1) for x in D.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
n=len(rows);assert n==79 and len({a for a,b in rows})==79
by={c:[i for i,(_,y) in enumerate(rows) if y==c] for c in classes}
assert sum(map(len,by.values()))==79
need=40
quot={c:divmod(need*len(by[c]),n) for c in classes}
counts={c:quot[c][0] for c in classes}
for c in sorted(classes,key=lambda c:(-quot[c][1],classes.index(c)))[:need-sum(counts.values())]:
 counts[c]+=1
key=lambda i:hashlib.sha256(('MMC-AMD-Dev40-20261123\n'+rows[i][0]).encode('utf-8')).hexdigest()
selected=sorted(i for c in classes for i in sorted(by[c],key=key)[:counts[c]])
assert len(set(selected))==40
counts_all=dict(Counter(c for _,c in rows))
pins=json.loads((old/'source_pins.json').read_text(encoding='utf-8-sig'))
test=dict(line.split('  ',1)[::-1] for line in (old/'results'/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines())
test_name='all8_predictions_with_labels.npz'
assert test_name in test
protocol=dict(status='LOCKED_BEFORE_COMBINED_SCORE_ANALYSIS', scope='retrospective exploratory mixed set; not a new independent final test',
   cohort_dev='original formal mmc-amd_val 79, no parameters fitted to these records, potentially influenced model selection',
   rejected_dev='internal122 used by upstream EI/MSRA, not eligible',
   sampling='40 of 79; per-label proportional largest remainder, class-index tie break, SHA256 sorting of fixed seed and record ID within class',
   seed='MMC-AMD-Dev40-20261123',selected_indices=selected,selected_count_by_class=counts,dev79_count_by_class=counts_all,
   dev79_SHA256=sha(D),original_test_n=79,original_test_archive_SHA256=test[test_name],
   cohort_sizes=dict(test79=79,dev40=40,combined119=119),
   class_order=classes,base_checkpoint_SHA256=pins['base_checkpoint_SHA256'],adapter_SHA256=pins['adapter_SHA256'],
   prediction_inputs='same eight frozen arms; never pool summary scores; reconstruct from logits and then recalculate',
   no_train=True,no_model_selection=True,no_test_forward=True,patient_overlap='UNKNOWN')
save('protocol.json',protocol)
print(json.dumps({k:protocol[k] for k in ('cohort_sizes','selected_count_by_class','dev79_count_by_class')},ensure_ascii=False))