"""Serial source, logic and uncertainty reviews; package only small diagnostic artifacts."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import tarfile
import numpy as np
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def now():return datetime.now().astimezone().isoformat()
def save(name,value):
    with (P/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
review=[];verified=read(P/'independent_verification.json');r=read(P/'analysis.json')
a=np.load(P/'verified_download/diagnostic_arrays.npz',allow_pickle=False)
assert verified['state']=='passed' and all(verified['checks'].values())
assert sha(P/'analysis.json')==verified['analysis_sha256']
assert sha(P/'all79_all_conditions.csv')==verified['case_table_sha256']
stage={'stage':1,'kind':'source','time':now(),'passed':True,'executor':'current main agent, serial',
       'observations':['Head441 and original79 logits reproduced exactly.',
           'Available local source and historical small-file SHA independently rehashed; large val cache hash verified on server.',
           'Successful run receipt records frozen parameters/buffers, absent gradients and unchanged source/cache SHA.',
           'All metric tables use canonical metrics.softmax; all1264 case rows independently verified.',
           'First diagnostic dtype replay failure retained and disclosed; strict matching passed in new attempt2.']}
save('review_1_source.json',stage);review.append(stage)
names=a['condition_names'].tolist();y=a['labels'];p=a['condition_scores'].argmax(2)
focus=np.isin(y,[1,2])&(p[:,0]==3);j=names.index('gate_onehot_joint')
assert [int((focus&(y==c)&(p[:,j]==y)).sum()) for c in [1,2]]==[6,3]
post=a['post_BN_logit_contributions']
votes=np.stack([post[i,:,3]-post[i,:,int(y[i])] for i in np.flatnonzero(focus)])
assert (votes>0).sum(0).tolist()==[17,13,9]
for n in names:
    m=r['metrics'][n]
    assert int(round(m['metrics']['accuracy']*79))-58==m['corrected_vs_DeMo']-m['new_errors_vs_DeMo']
assert r['metrics']['gate_onehot_joint']['corrected_vs_EI']==6
assert r['metrics']['gate_onehot_joint']['new_errors_vs_EI']==6
stage={'stage':2,'kind':'logic','time':now(),'passed':True,'executor':'current main agent, serial',
       'observations':['Net accuracy changes reconcile corrected minus newly wrong for every intervention.',
           'Known18 corrections separately distinguish dry andPCV, changed-but-wrong and stillwet.',
           'GateOnehotJoint6dry+3PCV corrections;11total fixes and2harms;6fixes/6harms relativeEI.',
           'Group-logit arithmetic uses effective BF16 operands and explicitly distinguishes output rounding.',
           'OnlyJoint retains original coefficient; onehotJoint changes magnitude; not conflated.',
           'Gate means not equated with contributions, CKA not equated with redundant task information.']}
save('review_2_logic.json',stage);review.append(stage)
text=(P/'DeMo门控与特征贡献诊断报告.md').read_text(encoding='utf8')
for phrase in ['唯一根因仍然证据不足','不训练、不更新参数、不访问Test','不证明 BN 偏置是唯一','历史Test知情选择','同79例被反复用于开发']:
    assert phrase in text
stage={'stage':3,'kind':'unverified_information','time':now(),'passed':True,'executor':'current main agent, serial',
       'observations':['Priority hypothesis is gate/evidence fusion mismatch, not a uniquely proven training cause.',
           'Frozen BN distribution shift and intervention amplitude confounds disclosed.',
           'Feature overlap and PCV failure persist; limited complementarity and newly wrong wet cases disclosed.',
           'No Test, significance, novelty or unbiased generalization claims; repeated79case validation and seed-selection limitation disclosed.',
           'No chosen deployment winner, new module or automatic training; server remains on; stop after delivery.']}
save('review_3_uncertainty.json',stage);review.append(stage)
save('completion_review.json',{'state':'passed','time':now(),'executor':'current main agent serial; no subagents',
      'stages':review,'report_sha256':sha(P/'DeMo门控与特征贡献诊断报告.md'),
      'decision':'Prioritize gate allocation/evidence fusion as a research hypothesis; unique cause insufficient. Diagnostic complete; pause.',
      'no_training':True,'no_Test':True,'historical_files_unchanged':True,'server_kept_on':True})
files=[p for p in P.iterdir() if p.is_file() and p.suffix in ['.py','.json','.csv','.md']]
files+=list((P/'verified_download').rglob('*'))
files=[p for p in files if p.is_file()]
assert all(p.stat().st_size<4_000_000 for p in files)
manifest={str(p.relative_to(P)).replace('\\','/'):sha(p) for p in files}
save('delivery_manifest.json',manifest)
with tarfile.open(P/'analysis_delivery.tar.gz','x:gz') as tar:
    for p in files+[P/'delivery_manifest.json']:tar.add(p,arcname=p.relative_to(P))
print(json.dumps({'reviews':'passed','files':len(files)+1,'archive_bytes':(P/'analysis_delivery.tar.gz').stat().st_size,
                 'archive_sha256':sha(P/'analysis_delivery.tar.gz')},ensure_ascii=False))
