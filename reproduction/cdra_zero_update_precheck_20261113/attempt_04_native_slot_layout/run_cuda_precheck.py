"""Tiny fixed TRAIN cached-CLS CUDA probe, zero optimizer/parameter updates."""
from pathlib import Path
import hashlib
import json
import subprocess
import time
import traceback
import numpy as np
import torch
from cdra_probe_module import TemporaryCDRA
from isolated_readout import FrozenReadout
from median_readout import CenteredMedianEvidence
from probe_common import gradients, pack, state, table, save, sha

HERE = Path(__file__).resolve().parent
START = time.monotonic()


def main():
    gpu = subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'], capture_output=True,text=True,check=True)
    assert not gpu.stdout.strip(), 'GPU occupied; stop without interrupting jobs'
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.reset_peak_memory_stats()
    pinned = json.loads((HERE/'payload_SHA256.json').read_text())
    assert all(sha(HERE/n)==s for n,s in pinned.items())
    review=json.loads((HERE/'pre_execution_review.json').read_text())
    assert sha(HERE/'train_probe_bundle.npz')==review['bundle_sha256']
    with np.load(HERE/'train_probe_bundle.npz',allow_pickle=False) as z:
        data={k:z[k].copy() for k in z.files}
    with np.load(HERE/'current_readout_state.npz',allow_pickle=False) as z:
        weights={k:z[k].copy() for k in z.files}
    assert len(data['ids'])==11 and data['features'].shape[1]==768
    assert np.array_equal(np.diff(data['offsets']),data['counts'])
    # Constant ordinary tensors; the original full EI is not constructed.
    op=TemporaryCDRA().cuda().float().eval()
    readout=FrozenReadout(weights,CenteredMedianEvidence()).cuda().eval()
    before_op=state(op);before_readout=state(readout)
    assert sum(p.numel() for p in op.parameters())==149024
    indices=data['source_indices'].tolist()
    batch8=[436,437,591,592,0,1,144,145]
    counts=[int(indices[int(np.flatnonzero(data['counts']==k)[0])]) for k in sorted(set(data['counts']))]
    outputs=[];params=[];mixed=[];checks=[];interface=[]
    for name, source_ids in [('real_first2_per_class',batch8),('real_first_per_candidate_count',counts)]:
        selected=[indices.index(i) for i in source_ids]
        f=torch.from_numpy(data['cfp'][selected].copy()).float().cuda()
        bags=[torch.from_numpy(data['features'][data['offsets'][i]:data['offsets'][i+1]].copy()).float() for i in selected]
        packed=tuple(x.cuda() for x in pack(f.cpu(),bags))
        labels=torch.from_numpy(data['labels'][selected].copy()).long().cuda()
        for bf in [False,True]:
            rows,prs,mix,out,baseline,gs=gradients(name,packed,labels,op,readout,bf)
            outputs.extend(rows);params.extend(prs);mixed.extend(mix)
            interface.append(dict(batch=name,native_BF16=bf,CFP_requires_grad=out['CFP'].requires_grad,
                corrected_OCT_requires_grad=out['corrected'].requires_grad,
                every_fresh_OCT_score_requires_grad=all(s.requires_grad for s in out['per_image_scores']),
                route_requires_grad=out['route'].requires_grad,
                detached_prediction_requires_grad=out['prediction'].requires_grad,
                fusion_for_loss_requires_grad=out['fusion_for_loss'].requires_grad,
                zero_initial_prediction_exact=torch.equal(out['prediction'],baseline['prediction'])))
            if bf:
                for key, refkey in [('CFP','CFP_logits'),('OCT','OCT_mean_logits'),('route','route'),('prediction','baseline_logits')]:
                    actual=baseline[key].detach().float().cpu().numpy();ref=data[refkey][selected]
                    checks.append(dict(batch=name,array=key,exact=bool(np.array_equal(actual,ref)),max_abs=float(abs(actual-ref).max())))
                for j,i in enumerate(selected):
                    lo,hi=data['offsets'][i:i+2]
                    actual=baseline['per_image_scores'][j].detach().float().cpu().numpy();ref=data['per_image_scores'][lo:hi]
                    checks.append(dict(batch=name,array='OCT_images_source_'+str(source_ids[j]),exact=bool(np.array_equal(actual,ref)),max_abs=float(abs(actual-ref).max())))
            if name=='real_first2_per_class' and bf:
                with (HERE/'train_initial_outputs.npz').open('xb') as f:
                    np.savez_compressed(f,ids=data['ids'][selected],labels=data['labels'][selected],counts=data['counts'][selected],
                        baseline=baseline['prediction'].detach().cpu().numpy(),cdra_prediction=out['prediction'].detach().cpu().numpy(),
                        fusion_for_loss=out['fusion_for_loss'].detach().cpu().numpy(),corrected_OCT=out['corrected'].detach().cpu().numpy())
    table('loss_gradient_groups.csv',outputs)
    table('loss_parameter_gradients.csv',params)
    table('shared_mixed_derivative.csv',mixed)
    table('native_BF16_readout_comparison.csv',checks)
    save('interface_gradient_receipt.json',interface)
    frozen=dict(original_head_router_before=before_readout,original_head_router_after=state(readout),
                CDRA_before=before_op,CDRA_after=state(op),original_gradients_None=all(p.grad is None for p in readout.parameters()),
                CDRA_gradients_None_after_autograd_grad=all(p.grad is None for p in op.parameters()),
                original_modules_eval=all(not m.training for m in readout.modules()),
                full_EI_not_constructed=True,full_checkpoint_not_updated=True,optimizer_instances=0,parameter_updates=0)
    assert before_readout==state(readout) and before_op==state(op)
    assert frozen['original_gradients_None'] and frozen['original_modules_eval'] and frozen['CDRA_gradients_None_after_autograd_grad']
    assert all(sha(HERE/n)==s for n,s in pinned.items())
    save('frozen_state_check.json',frozen)
    native=all(c['exact'] for c in checks)
    save('completed.json',dict(status='COMPLETED_ZERO_UPDATE',native_BF16_reference_exact=native,
        decision='ISOLATED_ENGINEERING_PASS' if native else 'NO_GO_NATIVE_EQUIVALENCE',parameters=149024,
        initial_shared_loss_gradients='EXACT_ZERO_EXPECTED',initial_shared_cosine='UNDEFINED_ZERO_NORM',
        mixed_derivative='shared dependency only, not actual initial shared gradient or post-update evidence',
        torch_version=torch.__version__,device=torch.cuda.get_device_name(0),elapsed_seconds=time.monotonic()-START,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        unique_train_records=11,no_79_evaluation=True,no_Test=True,encoder_forward_calls=0,
        optimizer_instances=0,parameter_updates=0,formal_training_started=False))
    print(json.dumps(dict(done=True,native_exact=native,seconds=time.monotonic()-START)),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        save('failed.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),parameter_updates=0,automatic_retry=False))
        raise
