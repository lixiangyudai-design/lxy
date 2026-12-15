"""Synthetic CPU compatibility only; no EI, labels, training, backward or optimizer."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import torch,json,hashlib,time,importlib.util
H=Path(__file__).resolve().parent
p=H/'author_code/FcaNet_layer.py'
source_hash=hashlib.sha256(p.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('reviewed_fca_author',p)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
torch.set_num_threads(1);torch.manual_seed(0);start=time.perf_counter()
a=module.MultiSpectralAttentionLayer(768,32,32,reduction=16,freq_sel_method='top1').eval()
b=module.MultiSpectralAttentionLayer(768,32,32,reduction=16,freq_sel_method='top16').eval()
b.fc.load_state_dict(a.fc.state_dict())
x=torch.randn(2,768,32,32)
with torch.inference_mode():
    ya=a(x);yb=b(x)
    assert ya.shape==yb.shape==x.shape and torch.isfinite(ya).all() and torch.isfinite(yb).all()
    dc=a.dct_layer(x)
    dc_error=float((dc-x.mean((2,3))*32).abs().max())
    assert dc_error<1e-5
    # Same-mean images with one selected non-DC component changed.
    x0=torch.ones(1,768,32,32);x1=x0.clone()
    selected_channel=768//16  # Second frequency group in the author's top16 list: (0,1).
    x1[:,selected_channel]+=0.5*b.dct_layer.weight[selected_channel]
    gap_delta=float((x1.mean((2,3))-x0.mean((2,3))).abs().max())
    top1_delta=float((a.dct_layer(x1)-a.dct_layer(x0)).abs().max())
    top16_delta=float((b.dct_layer(x1)-b.dct_layer(x0)).abs().max())
    assert gap_delta<1e-6 and top1_delta<1e-5 and top16_delta>0.49
    # Isolated candidate initialization proposal, not a change to EI or author source.
    for gate in [a,b]:gate.fc[2].weight.zero_()
    init_a=x*(2*a.fc(a.dct_layer(x)).view(2,768,1,1))
    init_b=x*(2*b.fc(b.dct_layer(x)).view(2,768,1,1))
    assert torch.equal(init_a,x) and torch.equal(init_b,x)
assert source_hash==hashlib.sha256(p.read_bytes()).hexdigest()
result=dict(status='SYNTHETIC_CPU_INTERFACE_PASS_NOT_EI_INTEGRATION',seed=0,torch=torch.__version__,
    input_shape=list(x.shape),output_shape=list(ya.shape),dtype=str(x.dtype),device=str(x.device),
    trainable_parameters_top1=sum(p.numel() for p in a.parameters() if p.requires_grad),
    trainable_parameters_top16=sum(p.numel() for p in b.parameters() if p.requires_grad),
    fixed_DCT_buffer_elements=sum(q.numel() for q in b.buffers()),
    fixed_DCT_buffer_bytes=sum(q.numel()*q.element_size() for q in b.buffers()),
    shared_MLP_initialization=True,DC_sqrt_HW_times_GAP_max_error=dc_error,
    synthetic_same_GAP_test=dict(GAP_max_change=gap_delta,DC_descriptor_max_change=top1_delta,top16_descriptor_max_change=top16_delta,
        interpretation='demonstrates a mathematical descriptor difference, not disease information or classification benefit'),
    proposed_identity_initialization=dict(rule='last MLP Linear weight zero; output gate=2*sigmoid(logit)',
        top1_bitwise_identity=True,top16_bitwise_identity=True,original_author_initialization_changed_in_isolated_objects_only=True),
    original_author_module_has_identity_init=False,pretrained_weights_required_for_layer=False,
    source_SHA256=source_hash,source_unchanged=True,original_EI_loaded=False,real_features_loaded=False,
    original_parameters_changed=False,backward=False,optimizer=False,training=False,GPU=False,Test=False,
    EI_forward_equivalence='NOT_RUN',BF16='NOT_RUN',seconds=time.perf_counter()-start)
with (H/'fcanet_cpu_probe.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=True,indent=2))
