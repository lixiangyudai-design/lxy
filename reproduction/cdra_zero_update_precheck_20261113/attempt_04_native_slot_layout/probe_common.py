"""CPU-only frozen-readout/autograd audit. No optimizer, updates or val access."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
import numpy as np
import torch
from torch.nn import functional as F
from cdra_probe_module import TemporaryCDRA
from isolated_readout import FrozenReadout

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REP = ROOT / 'reproduction'
READS = {}
STAGE = 'start'
START = time.monotonic()


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8388608), b''):
            h.update(block)
    return h.hexdigest()


def record(p):
    p = Path(p)
    READS[str(p)] = sha(p)
    return p


def read(p):
    return json.loads(record(p).read_text(encoding='utf-8-sig'))


def arr(p):
    with np.load(record(p), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def save(n, value):
    with (HERE / n).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def table(n, rows):
    if not rows:
        raise ValueError('No placeholder tables')
    with (HERE / n).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def state(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        a = value.detach().contiguous().cpu()
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(tuple(a.shape)).encode())
        h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def exact(a, b, label):
    if not torch.equal(a, b):
        raise AssertionError(f'{label}: max_abs={float((a.float()-b.float()).abs().max())}')


def import_median():
    path = record(REP / 'ei_oct_centered_median_live_verify_20261104/median_readout.py')
    spec = importlib.util.spec_from_file_location('original_median_for_cdra_probe', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CenteredMedianEvidence()


def pack(f, bags):
    out = torch.zeros((len(bags), max(map(len, bags)), 768), dtype=torch.float32)
    valid = torch.zeros(out.shape[:2], dtype=torch.bool)
    for i, bag in enumerate(bags):
        out[i, :len(bag)] = bag
        valid[i, :len(bag)] = True
    return f, out, valid


def group_vector(grads, names, prefix=None):
    values = [g.reshape(-1).double() for n, g in zip(names, grads) if prefix is None or n.startswith(prefix)]
    return torch.cat(values)


def gradients(batch_name, features, labels, op, readout, native_bf16):
    cf, oc, mask = features
    new_f, new_o = op(cf, oc, mask)
    exact(new_f, cf, 'zero CFP identity')
    exact(new_o, oc, 'zero OCT identity including K1 and padding')
    baseline = readout(cf, oc, mask, native_bf16)
    output = readout(new_f, new_o, mask, native_bf16)
    for key in ['CFP', 'OCT', 'corrected', 'route', 'prediction', 'fusion_for_loss']:
        exact(output[key], baseline[key], 'zero readout ' + key)
    assert not output['route'].requires_grad and not output['prediction'].requires_grad
    assert all(output[k].requires_grad for k in ['CFP', 'OCT', 'corrected', 'fusion_for_loss'])
    assert all(s.requires_grad for s in output['per_image_scores'])
    # Actual original heads are reapplied to the updated instances. The only
    # historic scores used by this program are read-only equivalence references.
    with torch.autocast(cf.device.type, dtype=torch.bfloat16, enabled=native_bf16):
        check_slots=[]
        for slot in range(new_o.shape[1]):
            source=torch.where(mask[:,slot,None],new_o[:,slot],new_o[:,0])
            source=source.to(torch.bfloat16) if native_bf16 else source
            check_slots.append(readout.oct_head(source).float())
        check_dense=torch.stack(check_slots,1)
        for row,m,scores in zip(check_dense,mask,output['per_image_scores']):
            exact(row[m],scores,'fresh updated per-image slot-major head')
    loss_f = F.cross_entropy(output['CFP'], labels)
    loss_o = F.cross_entropy(output['OCT'], labels)
    losses = {'fusion': F.cross_entropy(output['fusion_for_loss'], labels),
              'auxiliary_sum': loss_f + loss_o, 'CFP_auxiliary': loss_f, 'OCT_auxiliary': loss_o}
    named = list(op.named_parameters())
    names, params = zip(*named)
    all_grads = {}
    parameter_rows = []
    for lname, loss in losses.items():
        values = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        gs = []
        for (name, param), g in zip(named, values):
            connected = g is not None
            if not connected:
                g = torch.zeros_like(param)
            assert torch.isfinite(g).all()
            parameter_rows.append(dict(batch=batch_name, precision=(cf.device.type.upper()+'_BF16') if native_bf16 else (cf.device.type.upper()+'_FP32'),
                                       loss=lname, parameter=name, connected=connected,
                                       norm=float(g.double().norm()), loss_value=float(loss.detach())))
            gs.append(g)
        all_grads[lname] = gs
    rows = []
    for group, prefix in [('CFP_residual', 'cfp_residual.'), ('OCT_residual', 'oct_residual.'),
                          ('shared_bottleneck', 'shared.'), ('all_parameters', None)]:
        a = group_vector(all_grads['fusion'], names, prefix)
        b = group_vector(all_grads['auxiliary_sum'], names, prefix)
        an, bn = float(a.norm()), float(b.norm())
        cosine = float(torch.dot(a, b)/(an * bn)) if an > 0 and bn > 0 else None
        if prefix == 'shared.':
            assert an == 0 and bn == 0
        else:
            assert an > 0 and bn > 0
        rows.append(dict(batch=batch_name, precision=(cf.device.type.upper()+'_BF16') if native_bf16 else (cf.device.type.upper()+'_FP32'),
                         parameter_group=group, fusion_gradient_norm=an, auxiliary_gradient_norm=bn,
                         cosine=cosine, cosine_status='DEFINED' if cosine is not None else 'UNDEFINED_ZERO_NORM',
                         fusion_loss=float(losses['fusion'].detach()), auxiliary_loss=float(losses['auxiliary_sum'].detach())))
    # A nonzero mixed derivative shows dependency of the output-head gradient on
    # the shared bottleneck while EVERY parameter is still at its exact initial value.
    # This is not a nonzero initial shared loss gradient or a simulated update.
    mixed = []
    if not native_bf16:
        head_params = list(op.cfp_residual.parameters()) + list(op.oct_residual.parameters())
        shared_params = list(op.shared.parameters())
        for lname in ['fusion', 'auxiliary_sum']:
            hg = torch.autograd.grad(losses[lname], head_params, create_graph=True, retain_graph=True)
            projection = sum((g * torch.linspace(-1, 1, g.numel(), device=g.device).reshape_as(g)).sum() for g in hg)
            mg = torch.autograd.grad(projection, shared_params, retain_graph=True)
            assert all(torch.isfinite(g).all() for g in mg)
            mixed.append(dict(batch=batch_name, loss=lname, mixed_derivative_norm=float(torch.cat([g.flatten().double() for g in mg]).norm()),
                              interpretation='mixed derivative only; initial actual shared loss gradient remains zero'))
    # No .backward(), optimizer, parameter assignment or updates. autograd.grad
    # does not accumulate parameter .grad fields.
    assert all(p.grad is None for p in op.parameters())
    assert all(p.grad is None and not p.requires_grad for p in readout.parameters())
    return rows, parameter_rows, mixed, output, baseline, all_grads


def main():
    global STAGE
    torch.set_num_threads(2)
    torch.manual_seed(0)
    sys.dont_write_bytecode = True
    save('started.json', dict(pid=os.getpid(), parameter_updates=0, optimizer_instances=0))
    protocol = read(HERE / 'protocol.json')
    for n in ['cdra_probe_module.py', 'isolated_readout.py', 'run_precheck.py']:
        record(HERE / n)
    for n in ['nets/ei_fusion.py', 'nets/base_net.py', 'nets/processor.py', 'data/dataset.py',
              'reproduction/smsa_patch_adapter.py',
              'reproduction/ei_dsmil_patch_interface_20261108/cache_engine.py',
              'reproduction/ei_oct_centered_median_live_verify_20261104/integration_helpers.py']:
        record(ROOT / n)
    source = (ROOT / 'reproduction/ei_dsmil_patch_interface_20261108/cache_engine.py').read_text(encoding='utf-8')
    assert "F.cross_entropy(out['median'].float(),labels)" in source
    save('existing_fusion_interface_audit.json', dict(
        source='reproduction/ei_dsmil_patch_interface_20261108/cache_engine.py',
        original_fusion_for_loss_line=75, corrected_source_line=74,
        corrected_uses_replayed_modified_per_image_scores=True,
        modification_is_existing_self_op_not_TemporaryCDRA=True,
        actual_old_loss_reads_detached_median_line=82,
        production_CDRA_connection=False, isolated_probe_needed=True))
    STAGE = 'synthetic_cpu'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        fake = {k: np.asarray(torch.randn(shape).numpy() * 0.01) for k, shape in
                [('cfp_W',(4,768)),('cfp_b',(4,)),('oct_W',(4,768)),('oct_b',(4,)),('route_W',(2,1536)),('route_b',(2,))]}
        sf = torch.randn(3,768)
        sb = [torch.randn(k,768) for k in [1,2,4]]
    synthetic = pack(sf,sb)
    op = TemporaryCDRA().eval()
    assert sum(p.numel() for p in op.parameters()) == protocol['parameters_expected']
    synread = FrozenReadout(fake, import_median())
    initial = state(op)
    rows, prows, mixed, _, _, _ = gradients('synthetic_K1_K2_K4', synthetic, torch.tensor([0,1,2]), op, synread, False)
    altered = synthetic[1].clone()
    altered[~synthetic[2]] = 1e6
    a = op(*synthetic)
    b = op(synthetic[0],altered,synthetic[2])
    exact(a[0], b[0], 'padding cannot affect CFP residual average')
    exact(a[1][synthetic[2]],b[1][synthetic[2]],'padding cannot affect valid OCT outputs')
    before_out = synread(a[0],a[1],synthetic[2])
    after_out = synread(b[0],b[1],synthetic[2])
    exact(before_out['fusion_for_loss'],after_out['fusion_for_loss'],'padding cannot affect readout')
    # Input-only intervention checks that no historic per-image score bag is reused.
    changed = synthetic[1].clone()
    changed[2,0,0] += 0.1
    fresh = synread(synthetic[0], changed, synthetic[2])
    assert not torch.equal(fresh['per_image_scores'][2], before_out['per_image_scores'][2])
    assert state(op) == initial
    save('synthetic_check.json',dict(status='PASS',counts=[1,2,4],parameters=149024,
          zero_feature_identity=True,zero_readout_identity=True,padding_invariance=True,
          per_image_scores_recomputed_on_input_change=True,parameter_updates=0))
    table('synthetic_gradient_summary.csv', rows)
    table('synthetic_parameter_gradients.csv', prows)
    table('synthetic_shared_mixed_derivative.csv',mixed)
    STAGE='real_train_provenance'
    receipt_path=HERE/'readout_export_receipt.json'
    if not receipt_path.exists():
        save('partial_status.json',dict(status='SYNTHETIC_PASS_REAL_NOT_RUN',reason='Await current-source training features and original readout export',training_authorized=False))
        return
    receipt=read(receipt_path)
    assert receipt['base_checkpoint_sha256']=='0db171833280a5241d9c808f9bc950975d52034e9914e500312d4c0aa7ee4b63'
    assert receipt['checkpoint_unchanged'] and not receipt['GPU_used']
    assert sha(HERE/'current_readout_state.npz')==receipt['readout_sha256']
    assert sha(HERE/'current_train_CLS.npz')==receipt['current_train_sha256']
    current=arr(HERE/'current_train_CLS.npz')
    weights=arr(HERE/'current_readout_state.npz')
    paired=arr(REP/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz')
    provenance=read(REP/'lmf_integration_zero_train_20261104/verified_download/feature_provenance.json')
    remote_manifest=read(REP/'lmf_integration_zero_train_20261104/verified_download/remote_output_manifest.json')
    assert sha(REP/'lmf_integration_zero_train_20261104/verified_download/paired_train_CLS.npz')==remote_manifest['files']['paired_train_CLS.npz']['sha256']
    assert provenance['base_checkpoint_sha256']==receipt['base_checkpoint_sha256']
    assert provenance['adapter_sha256']=='6eed89ed3c8b8a1e3545c8bc075c0dedbc2c85a141620f6811e618af77ec5172'
    expected_inputs=read(REP/'lmf_integration_zero_train_20261104/verified_download/input_hashes.json')
    remote_train='/root/autodl-tmp/ei_reproduction_20261017/code/reproduction/nkm_single_screen_20261103/current_train_CLS.npz'
    assert expected_inputs[remote_train]==receipt['current_train_sha256']
    native=arr(REP/'ei_raw_patch_region_probe_20261108/train_baseline_reference.npz')
    export_manifest=read(REP/'ei_dsmil_patch_interface_20261108/verified_download/export_SHA256.json')
    metadata=arr(REP/'ei_dsmil_patch_interface_20261108/verified_download/train_metadata.npz')
    assert sha(REP/'ei_dsmil_patch_interface_20261108/verified_download/train_metadata.npz')==export_manifest['train_metadata.npz']
    for k in native:
        assert np.array_equal(native[k],metadata[k]),'Current training reference differs: '+k
    assert np.array_equal(current['ids'],paired['ids']) and np.array_equal(current['labels'],paired['labels'])
    assert np.array_equal(current['ids'],native['ids']) and np.array_equal(current['labels'],native['labels'])
    assert np.array_equal(current['offsets'],native['offsets'])
    assert np.array_equal(np.diff(current['offsets']),current['candidate_counts'])
    mapping=read(ROOT/'datasplit/mapping_mmc-amd.json')
    assert [mapping[k] for k in ['no_amd','dry_amd','pcv','wet_amd']]==list(range(4))
    annotation=record(ROOT/'datasplit/mmc-amd_train_balance/anno.txt')
    unique={}
    for line in annotation.read_text(encoding='utf-8-sig').splitlines():
        rid,label=line.split('\t')
        assert rid not in unique or unique[rid]==mapping[label]
        unique[rid]=mapping[label]
    assert len(unique)==610 and list(unique)==current['ids'].tolist()
    assert list(unique.values())==current['labels'].tolist()
    assert current['features'].shape==(int(current['offsets'][-1]),768)
    selected=[]
    for cls in range(4):
        selected.extend(np.flatnonzero(current['labels']==cls)[:2].tolist())
    assert len(selected)==8
    save('train_batch.json',dict(indices=selected,ids=current['ids'][selected].tolist(),labels=current['labels'][selected].tolist(),
         candidate_counts=current['candidate_counts'][selected].tolist(),selection=protocol['real_selection'],
         source='TRAIN_IN_SAMPLE deterministic cached preprocessing; not OOF',no_val_arrays_read=True))
    readout=FrozenReadout(weights,import_median())
    before_readout=state(readout)
    before_adapter=state(op)
    full_rows=[];full_prows=[];full_mixed=[];native_checks=[]
    sets=[('real_first2_per_class',selected)]
    structural=[int(np.flatnonzero(current['candidate_counts']==k)[0]) for k in sorted(set(current['candidate_counts']))]
    sets.append(('real_first_per_candidate_count',structural))
    for name,indices in sets:
        bags=[torch.from_numpy(current['features'][current['offsets'][i]:current['offsets'][i+1]].copy()).float() for i in indices]
        cf=torch.from_numpy(paired['cfp'][indices].copy()).float()
        packed=pack(cf,bags)
        labels=torch.from_numpy(current['labels'][indices].copy()).long()
        for bf16 in [False,True]:
            rows,prs,mix,output,baseline,gs=gradients(name,packed,labels,op,readout,bf16)
            full_rows.extend(rows);full_prows.extend(prs);full_mixed.extend(mix)
            if bf16:
                comparisons={'CFP':native['CFP_logits'][indices], 'OCT':native['OCT_mean_logits'][indices],
                             'route':native['route'][indices], 'prediction':native['baseline_logits'][indices]}
                for key,ref in comparisons.items():
                    value=baseline[key].detach().numpy()
                    native_checks.append(dict(batch=name,array=key,exact=bool(np.array_equal(value,ref)),
                                              max_abs=float(np.max(abs(value-ref)))))
                for j,i in enumerate(indices):
                    l,h=current['offsets'][i:i+2]
                    value=baseline['per_image_scores'][j].detach().numpy()
                    ref=native['native_per_view_OCT_logits'][l:h]
                    native_checks.append(dict(batch=name,array='per_image_OCT_record_'+str(i),exact=bool(np.array_equal(value,ref)),
                                              max_abs=float(np.max(abs(value-ref)))))
            if name=='real_first2_per_class' and not bf16:
                with (HERE/'initial_train_outputs.npz').open('xb') as f:
                    np.savez_compressed(f,ids=current['ids'][indices],labels=current['labels'][indices],
                          counts=current['candidate_counts'][indices],prediction=output['prediction'].detach().numpy(),
                          fusion_for_loss=output['fusion_for_loss'].detach().numpy(),corrected=output['corrected'].detach().numpy())
    table('loss_gradient_groups.csv',full_rows)
    table('loss_parameter_gradients.csv',full_prows)
    table('shared_mixed_derivative.csv',full_mixed)
    table('native_BF16_readout_comparison.csv',native_checks)
    exact_native=all(c['exact'] for c in native_checks)
    assert state(op)==before_adapter and state(readout)==before_readout
    assert all(p.grad is None for p in op.parameters()) and all(p.grad is None for p in readout.parameters())
    assert all(not m.training for m in readout.modules())
    assert not torch.cuda.is_initialized()
    assert all(sha(p)==digest for p,digest in READS.items())
    save('input_SHA256.json',READS)
    save('frozen_state_check.json',dict(original_readout_before=before_readout,original_readout_after=state(readout),
         cdra_before=before_adapter,cdra_after=state(op),original_head_and_route_gradients_None=True,
         original_modules_eval=True,original_readout_unchanged=True,cdra_unchanged=True,
         full_backbone_not_loaded=True,full_backbone_state_check='NOT_RUN',parameter_updates=0,optimizer_instances=0))
    save('completed.json',dict(status='COMPLETED_ZERO_UPDATE',synthetic='PASS',real_train_autograd='PASS',
         native_BF16_reference_exact=exact_native,zero_initial_output_exact=True,second_module_updated_scores='PASS',
         train_batch8=selected,additional_count_coverage=structural,parameters=149024,
         shared_initial_gradient='EXACT_ZERO_EXPECTED',shared_initial_cosine='UNDEFINED_ZERO_NORM',
         shared_mixed_derivative_test='dependency only, not evidence of post-update gradient alignment',
         full_backbone_and_GPU_runtime='NOT_RUN',training_authorized=False,
         decision='ENGINEERING_READOUT_PASS_REVIEW_REQUIRED' if exact_native else 'NO_GO_NATIVE_BF16_EQUIVALENCE',
         torch_version=torch.__version__,device='CPU',elapsed_seconds=time.monotonic()-START,
         no_Test=True,no_79_evaluation=True,optimizer_instances=0,parameter_updates=0))
    print(json.dumps(dict(done=True,native_exact=exact_native,seconds=time.monotonic()-START)),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        save('failed.json',dict(stage=STAGE,type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),
                              elapsed_seconds=time.monotonic()-START,parameter_updates=0,automatic_retry=False))
        raise
