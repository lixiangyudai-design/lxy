"""Targeted checks following the first audit, CPU only, no source fixes."""
import json
import pathlib
import torch
import verify_modules as audit

torch.manual_seed(20261020)
ROOT = pathlib.Path(__file__).resolve().parent
out = {}
o = ROOT / 'official'

# DIFF and PFGA: distinguish a renamed implementation from merely related code.
env = audit.load(path=next(o.glob('HOGformer__*.py')),
                 classes=['channel_shuffle', 'ElementScale', 'FFN_DIFF'])
a = audit.load(14)['DynamicInteractionFFN'](64)
b = env['FFN_DIFF'](64, 2, False)
mapping = {'feature_residual_scale': 'sigma', 'feature_decompose_conv': 'decompose',
           'input_projection': 'project_in', 'branch_large_kernel_dwconv': 'dwconv_5',
           'branch_dilated_dwconv': 'dwconv_dilated2_1', 'output_projection': 'project_out'}
state = {}
for k, v in a.state_dict().items():
    bits = k.split('.')
    bits[0] = mapping.get(bits[0], bits[0])
    if bits[-1] == 'channel_scale':
        bits[-1] = 'scale'
    state['.'.join(bits)] = v
b.load_state_dict(state, strict=True)
x = torch.randn(2, 64, 32, 32)
xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
ya, yb = a(xa), b(xb)
w = torch.randn_like(ya)
(ya*w).sum().backward(); (yb*w).sum().backward()
out['DIFF_vs_official'] = {'output_max_abs': float((ya-yb).abs().max().detach()),
                           'input_grad_max_abs': float((xa.grad-xb.grad).abs().max())}
pa = audit.load(38)['PFGA'](64)
pb = audit.load(path=next(o.glob('PFGNet__*.py')))['PFGA'](64)
pb.load_state_dict({k.replace('.dw_center.', '.dw_c.'):v for k,v in pa.state_dict().items()}, strict=True)
xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
ya, yb = pa(xa), pb(xb)
(ya*w).sum().backward(); (yb*w).sum().backward()
out['PFGA_vs_official'] = {'output_max_abs': float((ya-yb).abs().max().detach()),
                           'input_grad_max_abs': float((xa.grad-xb.grad).abs().max()),
                           'parameters_c64':sum(p.numel() for p in pa.parameters())}

# In WDAM, q/k are computed then overwritten. The first 2*C output filters
# of qkv and qkv_dwconv therefore receive exactly zero gradient.
wd = audit.load(46)['DWT_WindowAttention_SW'](64, 4, 32)
xw = x.clone().requires_grad_()
y0 = wd(xw)
(y0*w).sum().backward()
out['WDAM_qk_dead_slices'] = {
    'qkv_qk_grad_max': float(wd.qkv.weight.grad[:128].abs().max()),
    'qkv_v_grad_max': float(wd.qkv.weight.grad[128:].abs().max()),
    'depthwise_qk_grad_max': float(wd.qkv_dwconv.weight.grad[:128].abs().max())}
with torch.no_grad():
    wd.qkv.weight[:128].normal_(0,100)
    wd.qkv_dwconv.weight[:128].normal_(0,100)
    y1=wd(x)
out['WDAM_qk_dead_slices']['output_change_after_qk_mutation'] = float((y0.detach()-y1).abs().max())

# MHLA is a grouped 4D token operator, not a standard B,N,C drop-in attention.
mh = audit.load(12)['MHLA_Normed_Torch'](64, dropout=0, window_size=64, embed_len=1024)
try:
    mh(torch.randn(2,1024,64))
    out['MHLA_native_BNC'] = 'unexpected pass'
except Exception as e:
    out['MHLA_native_BNC'] = type(e).__name__+': '+str(e)
z=torch.randn(2,16,64,64,requires_grad=True)
v=mh(z);(v-torch.randn_like(v)).square().mean().backward()
out['MHLA_grouped']={'shape':list(v.shape),'finite':bool(torch.isfinite(v).all()),
                      'input_grad_finite':bool(torch.isfinite(z.grad).all())}
sp = audit.load(34)['SparsePromptModule']()
out['SparsePrompt_defaults'] = {'parameters':sum(p.numel() for p in sp.parameters()),
                               'input_channels':sp.prompt_router.in_features,
                               'output_channels':sp.prompt_refinement_conv.out_channels,
                               'expert_bank_shape':list(sp.prompt_expert_bank.shape)}
(ROOT/'edge_case_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=True,indent=2))
