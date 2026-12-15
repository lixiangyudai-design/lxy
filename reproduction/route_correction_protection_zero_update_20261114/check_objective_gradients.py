"""Real fit-cache derivatives only, no optimizer or candidate parameter update."""
from pathlib import Path
import csv,json,hashlib,time,itertools,traceback
import numpy as np
import torch
from torch.nn import functional as F
from route_residual import RouteConditionedResidual
from objectives import correction_and_protection,class_margins
P=Path(__file__).resolve().parent;R=P.parent;READS={};START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):READS[str(p)]=sha(p);return json.loads(p.read_text(encoding='utf-8'))
def mark(p):READS[str(p)]=sha(p);return p
def save(n,v):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def table(n,rows):
    with (P/n).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def state(m):return {n:hashlib.sha256(p.detach().numpy().tobytes()).hexdigest() for n,p in m.state_dict().items()}
def flatten(gs):return torch.cat([g.detach().double().reshape(-1) for g in gs])
def main():
    torch.set_num_threads(4);torch.manual_seed(0);p=read(P/'protocol.json')
    for path,h in p['source_model_SHA256'].items():assert sha(Path(path))==h;mark(Path(path))
    prior=read(R/'route_conditioned_residual_interface_20261114/interface_receipt.json');assert prior['state']=='PASS_ZERO_UPDATE_INTERFACE'
    path=Path(next(x for x in prior['source_SHA256'] if x.endswith('train_endpoint_diagnostics.npz')));assert sha(path)==prior['source_SHA256'][str(path)]
    split=read(R/'trust4conflict_prior_anchor_repair_20261114/split_locked.json');fit=np.array(split['fit_indices'])
    with np.load(mark(path),allow_pickle=False) as z:
        assert z['steps'][0]==0 and z['ids'][fit].tolist()==split['fit_ids']
        ids=z['ids'][fit].copy();y=torch.from_numpy(z['labels'][fit].copy());sf=torch.from_numpy(z['CFP'][0,fit].copy()).requires_grad_(True);so=torch.from_numpy(z['corrected'][0,fit].copy()).requires_grad_(True);g=torch.from_numpy(z['route'][0,fit].copy()).requires_grad_(True);base=torch.from_numpy(z['prediction'][0,fit].copy())
    audit=read(R/'route_conditioned_correction_feasibility_20261114/verified_outputs/execution_receipt.json');actionpath=R/'route_conditioned_correction_feasibility_20261114/verified_outputs/fit488_action_and_sensitivity.csv'
    with mark(actionpath).open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert [r['record_id'] for r in rows]==ids.tolist()
    actions=np.array([r['action_label'] for r in rows]);protect=torch.from_numpy(actions=='KEEP_OR_SAFE_INTERVAL');correct=torch.from_numpy(np.isin(actions,['INCREASE_CFP','INCREASE_OCT']));exclude=~(protect|correct)
    assert (int(protect.sum()),int(correct.sum()),int(exclude.sum()))==(449,28,11)
    assert torch.equal(base.argmax(1)==y,protect)
    model=RouteConditionedResidual().float().eval();initial=state(model);params=list(model.parameters());names=[n for n,_ in model.named_parameters()]
    out=model(sf,so,g);assert torch.equal(out['prediction'],base) and torch.count_nonzero(out['delta'])==0
    lc,lp=correction_and_protection(out['prediction'],base,y,correct,protect)
    gc_all=torch.autograd.grad(lc,params+[out['delta'],sf,so,g],retain_graph=True,allow_unused=True)
    gp_all=torch.autograd.grad(lp,params+[out['delta'],sf,so,g],retain_graph=True,allow_unused=True)
    assert all(a is None for a in gc_all[-3:]+gp_all[-3:])
    gc=gc_all[:len(params)];gp=gp_all[:len(params)];dc=gc_all[len(params)];dp=gp_all[len(params)]
    assert all(a is not None and torch.isfinite(a).all() for a in gc+gp)
    assert all(torch.count_nonzero(a)==0 for a in gp) and float(lp.detach())==0
    assert torch.count_nonzero(dc[exclude])==torch.count_nonzero(dp[exclude])==0
    assert torch.count_nonzero(dc[protect])==0 and torch.count_nonzero(dp[correct])==0
    G=flatten(gc);D=-G;assert torch.linalg.vector_norm(G)>0
    assert all(torch.count_nonzero(a)==0 for n,a in zip(names,gc) if n.startswith('hidden.'))
    # Output hidden activations are unchanged when only last9 coordinates move.
    with torch.no_grad():h=model.act(model.hidden(out['condition_features']))
    dweight=-gc[names.index('output.weight')].detach().double().reshape(-1);dbias=-gc[names.index('output.bias')].detach().double().reshape(())
    delta_dot=h.detach().double()@dweight+dbias
    scale=g.detach().double()[:,0]*g.detach().double()[:,1]/g.detach().double().sum(1)
    v=sf.detach().double()-so.detach().double();dv=(v.gather(1,y[:,None])-v)*scale[:,None]*delta_dot[:,None]
    rival=torch.arange(4)[None,:]!=y[:,None];pairdot=dv[rival].reshape(-1,3)
    prob=torch.softmax(base.detach().double(),1);err=prob.clone();err[torch.arange(len(y)),y]-=1
    per_ce_delta=scale*(err*v).sum(1);ce_dot=per_ce_delta*delta_dot
    neg=(-pairdot[protect]).clamp_min(0);quadratic=float(neg.square().mean())
    per_record=[]
    for i,r in enumerate(rows):per_record.append(dict(record_id=r['record_id'],true_class=int(y[i]),action=r['action_label'],delta_direction=float(delta_dot[i]),CE_direction=float(ce_dot[i]),true_margin_direction_min=float(pairdot[i].min()),true_margin_direction_max=float(pairdot[i].max()),decreasing_true_vs_rival_margins=int((pairdot[i]<0).sum()),protection_local_quadratic_coefficient=float((-pairdot[i]).clamp_min(0).square().mean()) if protect[i] else None,note='Local direction only, no update or classification flip evaluated'))
    groups={'pcv_correction':correct&(y==2),'wet_correction':correct&(y==3),'increase_CFP':torch.from_numpy(actions=='INCREASE_CFP'),'increase_OCT':torch.from_numpy(actions=='INCREASE_OCT')};subgrads={}
    for n,mask in groups.items():
        loss=F.cross_entropy(out['prediction'][mask],y[mask]);gg=torch.autograd.grad(loss,params,retain_graph=True);subgrads[n]=flatten(gg)
    cosines=[]
    for a,b in itertools.combinations(subgrads,2):
        x=subgrads[a];z=subgrads[b];cosines.append(dict(group_a=a,group_b=b,cosine=float(torch.dot(x,z)/(x.norm()*z.norm())),note='Separately normalized group means, not a reweighted combined objective'))
    # Independent synthetic margin variable, not a changed model parameter.
    artificial=torch.tensor([[1.,2.,3.]],requires_grad=True);reference=torch.tensor([[1.1,2.1,3.1]]);penalty=F.relu(reference-artificial).square().mean();pg=torch.autograd.grad(penalty,artificial)[0]
    assert torch.isfinite(pg).all() and (pg<0).all()
    assert state(model)==initial and all(p.grad is None for p in params) and all(sha(Path(k))==z for k,z in READS.items()) and not torch.cuda.is_initialized()
    table('per_record_correction_direction.csv',per_record);table('subgroup_gradient_cosines.csv',cosines)
    table('parameter_gradient_norms.csv',[dict(parameter=n,correction_norm=float(a.double().norm()),protection_norm=float(b.double().norm()),initial_hidden_zero_expected=n.startswith('hidden.')) for n,a,b in zip(names,gc,gp)])
    with (P/'zero_update_gradients_NOT_WEIGHTS.npz').open('xb') as f:np.savez_compressed(f,correction_gradient=G.numpy(),protection_gradient=flatten(gp).numpy(),**{n:v.numpy() for n,v in subgrads.items()})
    save('objective_gradient_receipt.json',dict(state='COMPONENTS_DEFINED_ZERO_UPDATE_COMPLETE',group_sizes=dict(protect=449,correct=28,exclude=11),correction_loss=float(lc.detach()),protection_loss=float(lp.detach()),correction_gradient_norm=float(G.norm()),protection_gradient_norm=0.,gradient_cosine='UNDEFINED_ZERO_PROTECTION_GRADIENT',correction_direction_loss_derivative=float(-torch.dot(G,G)),protected_records_with_any_decreasing_margin=int((pairdot[protect].min(1).values<0).sum()),protected_pairs_with_decreasing_margin=int((pairdot[protect]<0).sum()),protected_record_count=449,protected_pair_count=1347,protection_local_one_sided_quadratic_coefficient=quadratic,correction_records_with_decreasing_CE=int((ce_dot[correct]<0).sum()),correction_records_with_increasing_CE=int((ce_dot[correct]>0).sum()),correction_records_with_zero_CE=int((ce_dot[correct]==0).sum()),synthetic_violated_margin_restoring_gradient=True,source_SHA256=READS,state_before=initial,state_after=state(model),all_parameter_gradients_None=True,original_inputs_gradients_None=True,parameter_updates=0,optimizer_instances=0,DEV79=False,Test=False,training_objective_weight_or_lambda_selected=False,elapsed_seconds=time.monotonic()-START))
    print(json.dumps(dict(Lc=float(lc.detach()),Lp=float(lp.detach()),correction_norm=float(G.norm()),protected_decreasing_records=int((pairdot[protect].min(1).values<0).sum()),protected_decreasing_pairs=int((pairdot[protect]<0).sum()),protection_quadratic=quadratic,correction_CE_decreasing=int((ce_dot[correct]<0).sum()),correction_CE_increasing=int((ce_dot[correct]>0).sum()),cosines=cosines),indent=2))
if __name__=='__main__':
    try:main()
    except Exception as e:
        save('failed.json',dict(error=repr(e),traceback=traceback.format_exc(),updates=0,auto_retry=False));raise
