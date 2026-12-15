"""Lock the one-objective control; copy the prior model and training loop intact."""
from pathlib import Path
from datetime import datetime
import ast,csv,difflib,hashlib,json
H=Path(__file__).resolve().parent;OLD=H.parent/'pdf_lowdim_confidence_calibration_20261105'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(n,v):
 with (H/n).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
expected={str(Path(p).resolve()):s for s,p in [x.split('  ',1) for x in (OLD/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()]}
oldinput=OLD/'input_manifest.json';assert sha(oldinput)==expected[str(oldinput.resolve())]
for path,s in read(oldinput).items():
 path=str(Path(path).resolve())
 if path in expected:assert expected[path]==s
 expected[path]=s
old=read(OLD/'protocol.json');done=read(OLD/'completed.json');verified=read(OLD/'independent_verification.json');assert done['state']=='completed' and verified['status']=='PASS'
paths=dict(old['paths']);paths.update(TCP_control_predictions=str(OLD/'predictions_TRAIN_source_only.npz'),TCP_control_completed=str(OLD/'completed.json'),TCP_control_verified=str(OLD/'independent_verification.json'))
manifest={p:expected[str(Path(p).resolve())] for p in paths.values()}
for name in ['calibration.py','run.py','protocol.json','split_locked.json','input_manifest.json']:
 path=OLD/name;assert sha(path)==expected[str(path.resolve())];manifest[str(path)]=sha(path)
assert all(sha(p)==s for p,s in manifest.items())
with (H/'calibration.py').open('xb') as f:f.write((OLD/'calibration.py').read_bytes())
with (H/'split_locked.json').open('xb') as f:f.write((OLD/'split_locked.json').read_bytes())
original=(OLD/'run.py').read_text(encoding='utf-8');run=original
changes=[
 ('One fixed confidence calibration probe. No original model/DEV endpoint.','One correctness-objective control. No original model/DEV endpoint.'),
 ("scope='one CPU8-parameter calibration probe'","scope='one CPU8-parameter correctness-objective control'"),
 ("target=F.softmax(scores.double(),dim=2).gather(2,y[:,None,None].expand(-1,2,1)).squeeze(2).float().detach();assert np.array_equal(target.numpy(),prior_run['target_TCP'])",
  "tcp_reference=F.softmax(scores.double(),dim=2).gather(2,y[:,None,None].expand(-1,2,1)).squeeze(2).float().detach();assert np.array_equal(tcp_reference.numpy(),prior_run['target_TCP']);target=(scores.argmax(2)==y[:,None]).float().detach()"),
 ("STAGE='one_CPU_fit';opt=", "tcp_control=ar(p['paths']['TCP_control_predictions']);assert all(np.array_equal(tcp_control[k],tr[k]) for k in ['ids','labels']);assert np.array_equal(features.numpy(),tcp_control['features']) and np.array_equal(maximum.numpy(),tcp_control['maximum_Softmax']) and np.array_equal(tcp_reference.numpy(),tcp_control['target_TCP']);STAGE='one_CPU_fit';opt="),
 ("selected=[r for r in records if r['split']=='internal_development122'];sel=selection['internal_development122'];",
  "for rec in records:\n  ix=fit if rec['split']=='fit488' else hold;j=['CFP','OCT_ROBUST'].index(rec['branch']);rec['previous_8parameter_TCP_MSE']=float(np.mean((tcp_control['calibrated_TCP'][ix,j]-target.numpy()[ix,j])**2))\n for name,ix in [('fit488',fit),('internal_development122',hold)]:\n  correct=scores.argmax(2).numpy()==tr['labels'][:,None];ids=ix[correct[ix,0]!=correct[ix,1]];pick=(tcp_control['calibrated_TCP'][ids,0]<=tcp_control['calibrated_TCP'][ids,1]).astype(int);selection[name]['previous_8parameter_TCP_correct']=int(correct[ids,pick].sum())\n selected=[r for r in records if r['split']=='internal_development122'];sel=selection['internal_development122'];"),
 ("sel['previous_CLS_estimator_correct'],sel['always_OCT_correct'])", "sel['previous_CLS_estimator_correct'],sel['always_OCT_correct'],sel['previous_8parameter_TCP_correct'])"),
 ("target_TCP=target.numpy(),calibrated_TCP=pred", "target_correctness=target.numpy(),reference_true_class_probability=tcp_reference.numpy(),predicted_correctness=pred"),
 ("CFP_calibrated_TCP=float(pred[i,0]),OCT_calibrated_TCP=float(pred[i,1])", "CFP_predicted_correctness=float(pred[i,0]),OCT_predicted_correctness=float(pred[i,1])"),
 ("scope='calibration precheck only; not final fused model'", "scope='correctness-objective control only; not final fused model'"),
 ("dict(state='completed',fit_runs=1,updates=200", "dict(state='completed',target='branch_correctness_0_or_1',fit_runs=1,updates=200"),
]
for before,after in changes:
 assert run.count(before)==1,(before,run.count(before));run=run.replace(before,after,1)
def loopdump(source):
 tree=ast.parse(source);loops=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='range' and [getattr(v,'value',None) for v in n.iter.args]==[1,201]]
 assert len(loops)==1;return ast.dump(loops[0],include_attributes=False)
assert loopdump(original)==loopdump(run)
with (H/'run.py').open('x',encoding='utf-8',newline='') as f:f.write(run)
with (H/'run_vs_TCP_control.diff').open('x',encoding='utf-8') as f:f.write(''.join(difflib.unified_diff(original.splitlines(True),run.splitlines(True),fromfile=str(OLD/'run.py'),tofile=str(H/'run.py'))))
assert sha(H/'calibration.py')==sha(OLD/'calibration.py') and sha(H/'split_locked.json')==sha(OLD/'split_locked.json')
protocol=dict(created=datetime.now().astimezone().isoformat(),paths=paths,class_order=old['class_order'],device=old['device'],seed=old['seed'],parameters=old['parameters'],features=old['features'],predictor=old['predictor'],initial_prior=old['initial_prior'],initial_route=old['initial_route'],target='b_im=1[argmax frozen branch score_m equals TRAIN label_i]; shape[B,2], 0 or1',loss='same MSE, now binary per-branch Brier; not4-class Brier',optimizer=old['optimizer'],updates=old['updates'],batch=old['batch'],checkpoint=old['checkpoint'],split=old['split'],developer79=old['developer79'],criteria=dict(identity=old['criteria']['identity'],target_increment='both internal-development branch binary Brier/MSE strictly lower than maximumSoftmax measured against SAME0/1 labels',relative_increment='correct branch selections strictly greater than18/24 maximumSoftmax and previous8parameterTCP, and greater than15/24 CLS and13/24 alwaysOCT'),controlled_change='supervision target only; model source bytes, features, initialization, split, optimizer, training-loop AST and budget unchanged',metric_convention='all stored comparators rescored under0/1 labels; never compare TCP-regression MSE with binary Brier as if same endpoint',limits=old['limits']+['Borrow TMF correctness supervision only, not author whole framework','True-dry training source has zero branch errors; predicted-dry false positives are distinct','No test or DEV79 endpoint evaluation','Internal122 previously reused for design; not independent evaluation'],no_gpu=True,no_test=True,no_original_model_forward=True,no_79_endpoint=True,no_search=True,real_fit_runs=1,stop='Stop after this single objective control; no formal fusion or follow-up auto-run')
save('protocol.json',protocol);save('input_manifest.json',manifest)
save('single_factor_invariance.json',dict(model_source_bitwise_identical=True,model_source_sha256=sha(H/'calibration.py'),split_source_bitwise_identical=True,split_sha256=sha(H/'split_locked.json'),training_loop_AST_identical=True,training_loop_AST_sha256=hashlib.sha256(loopdump(run).encode()).hexdigest(),optimizer_identical=protocol['optimizer']==old['optimizer'],updates_identical=protocol['updates']==old['updates'],feature_definition_identical=True,init_definition_identical=True,previous_code_sha256=sha(OLD/'run.py'),new_code_sha256=sha(H/'run.py'),changed='target TCP -> argmax correctness0/1; reporting labels/metric rescoring only otherwise',source_comparison_diff='run_vs_TCP_control.diff'))
save('pre_execution_serial_review.json',dict(source='PASS prior code/data hashes, exact core and split copy verified',logic='PASS one changed training target; binary Brier comparisons share targets; no label-informed inference feature',unsupported_claims='PASS no claim binary target necessarily helps, original TMF replication, independent validation or new innovation',budget='one CPU200-update8parameter fit only',decision='RUN_SINGLE_OBJECTIVE_CONTROL'))
save('payload_SHA256.json',{n:sha(H/n) for n in ['prepare.py','calibration.py','run.py','run_vs_TCP_control.diff','protocol.json','input_manifest.json','split_locked.json','single_factor_invariance.json','pre_execution_serial_review.json']})
print(json.dumps(dict(state='LOCKED',controlled_change='TCP target to0/1correctness only',training_loop_AST_identical=True,parameters=8,updates=200,fit=488,internal_development=122)))
