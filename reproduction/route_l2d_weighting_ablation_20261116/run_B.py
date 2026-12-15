"""One sign-mass-matched row-uniform weighting ablation from ZERO initialization."""
from pathlib import Path
from datetime import datetime,timezone
import sys,csv,json,hashlib,time,traceback,random,importlib.util
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.nn import functional as F
from selector import FixedActionSelector
from single_label_metrics import evaluate,CLASS_NAMES
O=Path(__file__).resolve().parent;P=O.parent/'route_l2d_candidate_conditioned_screen_20261115'
READS={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reg(p,expected=None):
    p=Path(p);s=sha(p)
    if expected is not None:assert s==expected,p
    if p in READS:assert READS[p]==s
    READS[p]=s;return p
def rj(p):return json.loads(reg(p).read_text(encoding='utf-8-sig'))
def rc(p):
    with reg(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p,keys=None):
    with np.load(reg(p),allow_pickle=False) as z:return {k:z[k].copy() for k in (keys or z.files)}
def wj(n,x):
    with (O/n).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def wc(n,rr):
    assert rr
    with (O/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def unchanged():
    for p,s in READS.items():assert sha(p)==s,p
def main():
    start=time.perf_counter();pins={}
    for line in reg(P/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        s,name=line.split('  ',1);pins[str(Path(name).resolve())]=s
    def checked(p):return reg(p,pins[str(Path(p).resolve())])
    c=rj(checked(P/'execution_protocol.json'));src=c['sources']
    done=rj(checked(P/'run/completed.json'))
    for p,s in c['source_SHA256'].items():reg(p,s) # Source hashes only, not labels or held-out arrays.
    for name in ['selector.py','single_label_metrics.py']:
        assert sha(O/name)==sha(checked(P/name))
    checked(P/'run/R1_terminal0200.pt');checked(P/'run/R2_terminal0200.pt')
    assert torch.__version__==done['CPU_torch_version']
    t=load(src['prepared_training'],['R2_inputs','R2_gains','R2_weights','R2_record_ids','R2_action_names'])
    # Container has610 frozen input rows and IDs, no diagnosis labels. Only inputs from the109 fit pairs train.
    v=load(src['prepared_views'],['record_ids','fit_indices','internal_indices','R1_R2_candidate_conditioned','anchor_logits','fixed_candidate_logits'])
    ids=t['R2_record_ids'];gain=t['R2_gains'];fit=v['fit_indices'];hold=v['internal_indices']
    assert t['R2_inputs'].shape==(109,8) and len(set(ids))==82
    assert set(ids).issubset(set(v['record_ids'][fit])) and set(ids).isdisjoint(set(v['record_ids'][hold]))
    pos=int((gain==1).sum());neg=int((gain==-1).sum());assert pos+neg==109
    new=np.where(gain==1,(12/26)/pos,(14/26)/neg).astype(np.float64)
    assert np.isclose(new.sum(),1,rtol=0,atol=1e-14)
    assert abs(new[gain==1].sum()-t['R2_weights'][gain==1].sum())<1e-14
    assert abs(new[gain==-1].sum()-t['R2_weights'][gain==-1].sum())<1e-14
    protocol=dict(fixed_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization='User continued proposed one-row-uniform weighting ablation',
        question='Does equalizing distinct record contribution add value beyond expanded109-pair supervision?',
        arm='B_SIGN_MASS_MATCHED_ROW_UNIFORM',reference_arms=['R1_26_PAIRS','R2_RECORD_WEIGHTED109'],
        sole_change_vs_R2='Replace per-record/per-action weights with constant per-row weights within each gain sign',
        weights=dict(formula='w_i=(12/26)/N_pos for gain+1, (14/26)/N_neg for gain-1',N_pos=pos,N_neg=neg,
            positive_weight=float(new[gain==1][0]),negative_weight=float(new[gain==-1][0]),
            FP64_to_FP32_once=True,no_reweighting_during_training=True),
        head='Exact copy of R2 Linear8to1+bias,9 parameters, ALL ZERO initialization; NOT continued from terminalR2',
        input='Unchanged R2 candidate-conditioned8D with same fixed scaler',pairs=109,unique_fit_IDs=82,
        optimizer=c['optimizer'],betas=[.9,.999],eps=1e-8,seed=0,updates=200,
        precision='CPU FP32, same PyTorch version/thread count/deterministic setting as original R1/R2',
        objective='Unchanged sum(w*softplus(-gain*score))',action='score>0 adopts complete candidate, ties keep complete anchor',
        evaluation='Seal terminal then evaluate fit/internal once; no held-out checkpoint or threshold selection',
        purpose='Mechanism ablation only; do not select a new best model or overwrite R2',
        stops=['Nonfinite loss/gradient/weights','Missing or exactly zero gradient','Initialization fails anchor equivalence','Source hash changed'],
        no_original_model_forward=True,no_GPU=True,no_DEV79=True,no_Test=True,no_extra_seed=True,no_auto_followup=True,
        source_SHA256={str(p):s for p,s in READS.items()},
        script_SHA256={n:sha(O/n) for n in ['run_B.py','selector.py','single_label_metrics.py']})
    wj('protocol.json',protocol)
    wc('fixed_row_weights.csv',[dict(record_id=str(ids[i]),action=str(t['R2_action_names'][i]),gain=int(gain[i]),
        R2_weight=float(t['R2_weights'][i]),B_weight=float(new[i])) for i in range(109)])
    mass=[]
    for name in sorted(set(t['R2_action_names'].tolist())):
        mask=t['R2_action_names']==name
        for sg in [-1,1]:
            m=mask&(gain==sg)
            mass.append(dict(action=str(name),gain=sg,rows=int(m.sum()),R2_mass=float(t['R2_weights'][m].sum()),B_mass=float(new[m].sum())))
    wc('weight_mass_by_source.csv',mass)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    model=FixedActionSelector();params=list(model.parameters());assert sum(p.numel() for p in params)==9
    xx=torch.tensor(t['R2_inputs'].copy(),dtype=torch.float32);yy=torch.tensor(gain.copy(),dtype=torch.float32);ww=torch.tensor(new.copy(),dtype=torch.float32)
    with torch.inference_mode():
        s=model(torch.tensor(v['R1_R2_candidate_conditioned'].copy()))
        out,ad=model.choose(s,torch.tensor(v['anchor_logits'].copy()),torch.tensor(v['fixed_candidate_logits'].copy()))
    assert torch.count_nonzero(s)==0 and not ad.any() and np.array_equal(out.numpy(),v['anchor_logits'])
    initial_loss=(ww*F.softplus(-yy*model(xx))).sum();initial_loss.backward()
    measured=np.concatenate([p.grad.detach().numpy().reshape(-1).astype(float) for p in params])
    expected=np.r_[-.5*(t['R2_inputs'].astype(float).T@(ww.numpy().astype(float)*gain)),-.5*np.sum(ww.numpy().astype(float)*gain)]
    assert np.isfinite(measured).all() and np.linalg.norm(measured)>0 and np.allclose(measured,expected,rtol=1e-5,atol=1e-7)
    assert all(torch.count_nonzero(p)==0 for p in params)
    model.zero_grad(set_to_none=True)
    wj('initialization_and_gradient_receipt.json',dict(all610_initial_logits_bitwise_anchor=True,precheck_updates=0,
        parameters=9,gradient_max_error=float(np.abs(measured-expected).max()),gradient_norm=float(np.linalg.norm(measured)),
        positive_mass_FP32=float(ww[yy==1].sum()),negative_mass_FP32=float(ww[yy==-1].sum())))
    R=O/'run';R.mkdir(exist_ok=False)
    wj('run/started.json',dict(new_fits=1,updates=200,protocol_SHA256=sha(O/'protocol.json')))
    opt=torch.optim.Adam(params,lr=.001,weight_decay=0.)
    trace=[]
    for step in range(1,201):
        opt.zero_grad(set_to_none=True)
        loss=(ww*F.softplus(-yy*model(xx))).sum();assert torch.isfinite(loss)
        loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        gn=float(np.linalg.norm(np.concatenate([p.grad.detach().numpy().reshape(-1) for p in params])));assert gn>0
        opt.step();assert all(torch.isfinite(p).all() for p in params)
        trace.append(dict(step=step,loss_before=float(loss.detach()),gradient_norm=gn))
    opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params)
    unchanged()
    cp=R/'B_terminal0200.pt';torch.save(dict(state_dict=model.state_dict(),updates=200,protocol_SHA256=sha(O/'protocol.json')),cp)
    wc('run/training_trace.csv',trace)
    wj('run/terminal_sealed.json',dict(checkpoint_SHA256=sha(cp),internal_label_arrays_opened=False,updates=200))
    evaluate_terminal(c,v,model.eval())
    unchanged()
    wc('source_manifest.csv',[dict(path=str(p),SHA256_before=s,SHA256_after=sha(p),unchanged=True) for p,s in READS.items()])
    wj('run/completed.json',dict(state='COMPLETE_ONE_FIXED_WEIGHTING_ABLATION',new_fits=1,updates=200,
        checkpoint_SHA256=sha(cp),elapsed_seconds=time.perf_counter()-start,source_hashes_unchanged=True,
        CPU_torch_version=torch.__version__,no_original_model_forward=True,GPU=False,Test=False,DEV79=False,no_auto_followup=True))

def evaluate_terminal(c,v,model):
    src=c['sources'];spec=importlib.util.spec_from_file_location('locked_checker',src['checker'])
    checker=importlib.util.module_from_spec(spec);spec.loader.exec_module(checker)
    overall=[];classes=[];records=[];contrasts=[];gates={}
    for sub,ik in [('fit488','fit_indices'),('internal122','internal_indices')]:
        z=load(P/f'run/{sub}_predictions.npz');ix=v[ik]
        assert np.array_equal(v['record_ids'][ix],z['record_ids'])
        with torch.inference_mode():
            score=model(torch.tensor(v['R1_R2_candidate_conditioned'][ix].copy()))
            out,ad=model.choose(score,torch.tensor(z['anchor_logits'].copy()),torch.tensor(z['candidate_logits'].copy()))
        arrays={'ANCHOR':z['anchor_logits'],'R1':z['R1_logits'],'B':out.numpy(),'R2':z['R2_logits']};y=z['labels']
        met={}
        for name,a in arrays.items():
            m=evaluate(a,y)['metrics']['softmax'];met[name]=m;pred=a.argmax(1);anchor=arrays['ANCHOR'].argmax(1)
            overall.append(dict(subset=sub,model=name,correct=int((pred==y).sum()),
                **{k:m[k] for k in ['mAP','mAUC','mS2','Precision','Recall','F1','accuracy']},
                corrected_vs_anchor=int(((anchor!=y)&(pred==y)).sum()),new_errors_vs_anchor=int(((anchor==y)&(pred!=y)).sum())))
            for k,cn in enumerate(CLASS_NAMES):classes.append(dict(subset=sub,model=name,class_name=cn,n=m['class_support'][k],
                AP=m['class_AP'][k],AUC=m['class_AUC'][k],Precision=m['class_precision'][k],Recall=m['recall'][k],F1=m['class_F1'][k],
                confusion_matrix_row=json.dumps(m['confusion_matrix'][k])))
        gates[sub]=checker.check(z['record_ids'],out.numpy(),sub)
        for left,right in [('R1','B'),('B','R2')]:
            a=arrays[left].argmax(1);b=arrays[right].argmax(1)
            contrasts.append(dict(subset=sub,reference=left,comparison=right,corrected=int(((a!=y)&(b==y)).sum()),
                new_errors=int(((a==y)&(b!=y)).sum()),mAP_delta=met[right]['mAP']-met[left]['mAP'],
                mAUC_delta=met[right]['mAUC']-met[left]['mAUC'],F1_delta=met[right]['F1']-met[left]['F1']))
        with (O/f'run/{sub}_predictions.npz').open('xb') as f:np.savez_compressed(f,record_ids=z['record_ids'],labels=y,
            anchor_logits=z['anchor_logits'],candidate_logits=z['candidate_logits'],R1_logits=z['R1_logits'],R2_logits=z['R2_logits'],
            B_logits=out.numpy(),B_score=score.numpy(),B_adopt=ad.numpy())
        for i,rid in enumerate(z['record_ids']):
            row=dict(subset=sub,record_id=str(rid),true_class=CLASS_NAMES[y[i]],B_score=float(score[i]),B_adopt=bool(ad[i]))
            for name,a in arrays.items():
                row[name+'_pred']=CLASS_NAMES[a[i].argmax()]
                for k,cn in enumerate(CLASS_NAMES):row[name+'_logit_'+cn]=float(a[i,k])
            records.append(row)
    wc('run/comparison_metrics.csv',overall);wc('run/per_class_metrics.csv',classes);wc('run/per_record_predictions.csv',records)
    wc('run/pairwise_contrasts.csv',contrasts);wj('run/protection_gates.json',gates)
    print(json.dumps(dict(internal_metrics=[r for r in overall if r['subset']=='internal122'],contrasts=contrasts),ensure_ascii=True,indent=2))

if __name__=='__main__':
    try:main()
    except Exception:
        p=O/('run/failure.json' if (O/'run').exists() else 'preflight_failure.json')
        if not p.exists():
            with p.open('x',encoding='utf-8') as f:json.dump(dict(state='STOP_NO_AUTO_RETRY',traceback=traceback.format_exc()),f,indent=2)
        raise
