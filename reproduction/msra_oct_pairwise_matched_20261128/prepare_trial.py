"""Lock the only new arm from the prior, exact CE control."""
from pathlib import Path
import hashlib
import json
import difflib

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'msra_supcon_paired_screen_20261101'
CONTROL = PRIOR/'verified_download/CE_ONLY'
GATE = HERE.parent/'msra_pcv_wet_pairwise_native_probe_20261124/server_20261128_native_receipt.json'
REMOTE_ROOT = '/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/'
REMOTE_PRIOR = REMOTE_ROOT+PRIOR.name
REMOTE_GATE = REMOTE_ROOT+'msra_pcv_wet_pairwise_native_probe_20261128/native_receipt.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        handle.write(value)


def dump(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'Historical source does not have a unique anchor: {old[:130]!r}')
    return source.replace(old, new, 1)


p0=read(PRIOR/'protocol.json')
initial=read(CONTROL/'initialization.json')
completed=read(CONTROL/'completed.json')
pre=read(GATE)
assert initial['seed']==p0['seed']==0 and completed['iterations']==147
assert initial['base_state_sha256']==p0['base_state_sha256']
assert initial['adapter_state_sha256']==p0['initial_adapter_state_sha256']
assert initial['initial_adapter_sha256']==p0['initial_adapter_sha256']
assert completed['initial_adapter_state']==initial['adapter_state_sha256']
assert pre['state']=='NATIVE_CUDA_BF16_GRADIENT_CHECK_PASSED'
assert pre['parameter_updates']==0 and pre['state_after']==pre['state_before']
trace=read(CONTROL/'training_batch_trace.json')
assert [i['step'] for i in trace]==list(range(1,148))

keys=('original_config','base_checkpoint','base_checkpoint_sha256','base_state_sha256',
      'initial_adapter_checkpoint','initial_adapter_sha256','initial_adapter_state_sha256',
      'training_params','augmentation_params','seed','updates_per_arm')
p={k:p0[k] for k in keys}
p.update(arms=['CE_ONLY','CE_RANK'], primary='single OCT, final EI fusion, fixed step147',
         secondary='historical native mean for paired workflow',
         rank_weight=0.2, fixed_steps=[0,147], new_control_updates=0, new_rank_updates=147,
         loss='Historical EI loss + 0.2 * mean softplus(PCV_margin-wet_margin) on pre-detach OCT logits',
         margin='wet_amd raw logit minus pcv raw logit',
         weight_reason='0.2 fixed from the two training-only gradients: weighted rank norm was 0.485 and 0.019 times the CE norm; no tuning',
         no_test=True, ce_control=REMOTE_PRIOR+'/CE_ONLY',
         controlled_primary_checks=[
             'strictly higher PCV/wet pairwise AUC of the final EI fused margin than CE_ONLY147',
             'two directional PCV/wet error counts each no higher than CE_ONLY147',
             'four-class correct count and PCV/wet recalls no lower than CE_ONLY147',
         ],
         report_all_class_recalls_and_flips=True)
original=(PRIOR/'run_trial.py').read_text(encoding='utf-8-sig')
s=replace_once(original,'Two fixed147-update loss controls on the same trained original MSRA.',
               'One fixed147-update OCT ranking arm paired to the unchanged historical CE control.')
s=replace_once(s,"    from reproduction.supcon_msra_gradient_precheck_20261101.supcon_loss import different_record_supcon\n",'')
i=s.index("    for filename in ['protocol.json','input_manifest.json','run_trial.py','run_serial.py','historical_start_val.npz']:")
j=s.index("    cfg=read(p['original_config']);tp=cfg['training_params']",i)
s=s[:i]+"""    for filename in ['protocol.json','input_manifest.json','run_trial.py']:
        sources[str(OUT/filename)]=sha(OUT/filename)
    gate=read("""+repr(REMOTE_GATE)+""")
    assert gate['state']=='NATIVE_CUDA_BF16_GRADIENT_CHECK_PASSED' and gate['parameter_updates']==0
    control_trace=read(Path(p['ce_control'])/'training_batch_trace.json')
    assert [item['step'] for item in control_trace]==list(range(1,148))
"""+s[j:]
i=s.index("        def backward(original_loss):")
j=s.index("        proc._backward=backward",i)
s=s[:i]+"""        def backward(original_loss):
            z=work['scores']['1'].float()
            assert z.shape==(8,4) and z.requires_grad
            indices={}
            for i,rid in enumerate(audit['pending']):
                indices.setdefault(rid,i)
            positions=list(indices.values())
            y=work['labels'].to(z.device)[positions]
            margin=(z[:,3]-z[:,2])[positions]
            a=margin[y==2];b=margin[y==3]
            pairs=a.numel()*b.numel()
            rank=F.softplus(a[None,:]-b[:,None]).mean() if pairs else z.new_zeros(())
            weight=p['rank_weight']
            total=original_loss+weight*rank if pairs else original_loss
            assert torch.isfinite(total)
            step=audit['step'];lr=proc.opt.get_lr()
            losses.append(dict(step=step,original_loss=float(original_loss.detach()),
                ranking_loss=float(rank.detach()),weighted_ranking_loss=weight*float(rank.detach()),
                total_loss=float(total.detach()),lr=lr,PCV=a.numel(),wet_AMD=b.numel(),pairs=pairs))
            metadata.append(dict(step=step,pcv=a.numel(),wet_amd=b.numel(),pairs=pairs,unique=len(positions)))
            original_backward(total);work['total']=total
"""+s[j:]
s=replace_once(s,"            traces.append(dict(step=step,ids=list(audit['pending']),labels=ys.cpu().tolist(),augmented_input_sha256=h.hexdigest()))",
"""            entry=dict(step=step,ids=list(audit['pending']),labels=ys.cpu().tolist(),augmented_input_sha256=h.hexdigest())
            assert entry==control_trace[step-1],f'Augmented training input mismatch before update {step}'
            traces.append(entry)""")
i=s.index("            for key in ('0','1'):")
j=s.index("            try:",i)
s=s[:i]+"""            def capture_oct(module,args,out):
                assert '1' not in work['scores']
                work['scores']['1']=out
            handles.append(model.second_backbones['1'].fc.register_forward_hook(capture_oct))
"""+s[j:]
i=s.index("            if self.iteration==0:")
j=s.index("            metrics=",i)
s=s[:i]+"""            if self.iteration==0:
                with np.load(Path(p['ce_control'])/'validation_step0000.npz',allow_pickle=False) as reference:
                    assert all(np.array_equal(data[k],reference[k]) for k in ['ids','labels','single','mean','counts'])
"""+s[j:]
s=replace_once(s,"primary='fixed147 mean; no validation checkpoint selection'","primary='fixed147 single; no validation checkpoint selection'")
s=replace_once(s,"validation_step=self.iteration,mean_metrics=metrics['mean']","validation_step=self.iteration,single_metrics=metrics['single']")
s=replace_once(s,"loss_weight=p['loss_weight'][arm],temperature=p['temperature'],optimizer_only_MSRA=True",
               "rank_weight=p['rank_weight'],optimizer_only_MSRA=True")
s=replace_once(s,"    if arm!='CE_ONLY':assert traces==read(OUT/'CE_ONLY/training_batch_trace.json'),'Actual augmented batches not paired'",
               "    assert traces==control_trace,'Actual augmented batches not paired'")
s=replace_once(s,"choices=['CE_ONLY','CE_SUPCON']);arm=parser.parse_args().arm",
               "choices=['CE_SUPCON']);parser.parse_args();arm='CE_RANK'")
s=replace_once(s,"    dest=OUT/arm;dest.mkdir(exist_ok=False);", "    dest=OUT/'CE_SUPCON';dest.mkdir(exist_ok=False);")
compile(s,'run_trial.py','exec')
manifest=read(PRIOR/'input_manifest.json')
for name in ('initialization.json','completed.json','training_batch_trace.json',
             'validation_step0000.npz','validation_step0147.npz'):
    manifest[p['ce_control']+'/'+name]=sha(CONTROL/name)
manifest[REMOTE_GATE]=sha(GATE)
names=('run_trial.py','protocol.json','input_manifest.json')
write(HERE/names[0],s)
dump(HERE/names[1],p)
dump(HERE/names[2],manifest)
write(HERE/'changes_from_CE_harness.diff',''.join(difflib.unified_diff(
    original.splitlines(keepends=True),s.splitlines(keepends=True),
    fromfile='historical_run_trial.py',tofile='run_trial.py')))
tmp=HERE/'launch_request.tmp'
dump(tmp,{n:sha(HERE/n) for n in names})
tmp.rename(HERE/'launch_request.json')
