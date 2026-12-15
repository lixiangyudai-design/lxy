from pathlib import Path
import json,csv,hashlib,ast,datetime
P=Path(__file__).resolve().parent
m=json.loads((P/'source_manifest.json').read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(Path(p))==h for p,h in m['local_inputs'].items())
assert all(sha(P/r['snapshot'])==r['SHA256'] for r in m['external_sources'])
# Parse source text only. No imports of author code or torch; no model objects.
for r in m['external_sources']:
    if r['path'].endswith('.py'):ast.parse((P/r['snapshot']).read_text(encoding='utf-8'))
def table(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
table('interface_shapes_and_parameters.csv',[
    dict(component='CFP referral',feature_shape='[B,768]',belief_shape='[B,4]',output_evidence_shape='[B,2]',trust_shape='[B,1]',parameters=2*768*4+2,basis='Static Bilinear(D,4,2) with bias; not instantiated'),
    dict(component='OCT referral',feature_shape='[B,768]',belief_shape='[B,4]',output_evidence_shape='[B,2]',trust_shape='[B,1]',parameters=2*768*4+2,basis='Static formula; not instantiated'),
    dict(component='Joint pseudo-view referral',feature_shape='[B,1536]',belief_shape='[B,4]',output_evidence_shape='[B,2]',trust_shape='[B,1]',parameters=2*1536*4+2,basis='Author additional pseudo-view; static formula'),
    dict(component='All author referral heads',feature_shape='2 native views + joint pseudo-view',belief_shape='3 x [B,4]',output_evidence_shape='3 x [B,2]',trust_shape='3 x [B,1]',parameters=24582,basis='Static sum; no model construction')])
table('comparison_with_prior_estimators.csv',[
    dict(method='CLS_TCP',inputs='CLS768 each branch',function='Linear768to1 + sigmoid',parameters=1538,target='true class probability',known_result='15/24 internal branch selection; not fresh evaluation',new_vs_referral='No bilinear feature-belief interaction'),
    dict(method='Correctness8',inputs='maximum + top1-top2 + entropy',function='Linear3to1 per branch with neutral probability correction',parameters=8,target='binary correctness MSE',known_result='18/24 internal branch selection, no gain vs maxSoftmax',new_vs_referral='Correctness target already attempted; referral uses richer input'),
    dict(method='RelativeRanking16',inputs='3 confidence stats + ordered4 probabilities',function='Linear7to1 per branch',parameters=16,target='relative branch ranking on informative disagreements',known_result='18/24 with1 correction and1 new selection error vs maxSoftmax',new_vs_referral='No CLS multiplicative interaction'),
    dict(method='AuthorReferral_for_EI_dimensions',inputs='CLS + evidential belief, includes joint pseudo-view',function='Bilinear(D,4,2)+Softplus',parameters=24582,target='correctness evidential warmup then fused evidential classification',known_result='NOT_RUN_ON_EI',new_vs_referral='Capacity and conditioning differ, not new raw image information')])
review=[dict(stage='source',status='PASS',finding='Six source snapshots pinned to exact author commit and local input SHA verified. AST parsed, no source execution.'),dict(stage='logic',status='PASS_WITH_LIMITS',finding='Two-class trust distinguished from per-disease route; joint pseudo-view counted; scalar evidence discount differs from EI logits route; correctness warmup distinguished from later fusion objective.'),dict(stage='unproven_information',status='PASS',finding='Static parameter count not claimed as runtime measurement; no OOF, calibration, negative-flip protection, new disease evidence or training benefit claimed. Prior experiments not treated as a test of the new head.')]
log=dict(completed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),status='STATIC_AUDIT_COMPLETE',decision='NO_GO_DIRECT_PORT_AND_TRAINING',conditional_component='Bilinear feature-belief confidence readout only; efficacy inconclusive; not implemented',source_commit=m['commit'],read_files=m['local_inputs'],author_sources=m['external_sources'],model_instantiations=0,model_forward_calls=0,autograd_calls=0,parameter_updates=0,GPU_jobs=0,server_calls=0,prediction_arrays_read=False,Test_data_access=False,old_files_changed=False,serial_reviews=review,stop='STOP_WAIT_USER_REVIEW')
with (P/'execution_and_serial_review.json').open('x',encoding='utf-8') as f:json.dump(log,f,ensure_ascii=False,indent=2)
with (P/'SHA256SUMS.txt').open('x',encoding='utf-8',newline='\n') as f:
    for p in sorted(P.iterdir()):
        if p.is_file() and p.name!='SHA256SUMS.txt':f.write(sha(p)+'  '+p.name+'\n')
print('Static audit complete. Author source and original local file SHA unchanged. No model created or executed.')
