"""Fixed-budget CCF repair: freeze EI+MSRA and add a baseline KL anchor.

CCF arithmetic and initialization are reused unchanged. One forward supplies both
fixed baseline logits and candidate logits; no second teacher network is run.
"""
import types
import torch
from torch.nn import functional as F
from reproduction.ccf_residual_20261021 import (attach_ccf, load_msra_baseline,
                                                write_delta, cpu_unit)


def anchor_kl(candidate, baseline):
    return F.kl_div(F.log_softmax(candidate.float(), dim=1),
                    F.softmax(baseline.float().detach(), dim=1), reduction='batchmean')


def attach_anchored_ccf(model):
    attach_ccf(model)
    model._anchor_original_base_forward = model._ccf_original_forward
    def base_forward(self, xs):
        result = self._anchor_original_base_forward(xs)
        self._anchor_base_logits = result[0].detach()
        return result
    model._ccf_original_forward = types.MethodType(base_forward, model)
    model._anchor_original_candidate_forward = model.forward
    def candidate_forward(self, xs):
        result = self._anchor_original_candidate_forward(xs)
        self._anchor_candidate_logits = result[0]
        return result
    model.forward = types.MethodType(candidate_forward, model)
    return model


def processor_type():
    from nets.processor import ProcessorEI
    class AnchoredProcessorEI(ProcessorEI):
        def _backward(self, original_loss):
            raw = self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
            new, base = raw._anchor_candidate_logits, raw._anchor_base_logits
            assert new.requires_grad and not base.requires_grad
            kl = anchor_kl(new, base)
            assert torch.isfinite(kl) and float(kl.detach()) >= -1e-6
            self._anchor_kl_detached = kl.detach()
            self.last_anchor_components = {
                'original_total_loss': float(original_loss.detach()),
                'CCF_CE': float(F.cross_entropy(new.float(), self._anchor_labels).detach()),
                'baseline_CE': float(F.cross_entropy(base.float(), self._anchor_labels).detach()),
                'KL_base_to_new': float(kl.detach()),
                'effective_CCF_objective': float((F.cross_entropy(new.float(), self._anchor_labels) + kl).detach()),
                'total_loss_with_anchor': float((original_loss + kl).detach()),
                'lambda_KL': 1.0,
            }
            super()._backward(original_loss + kl)

        def fit(self, xs, ys, device, **kw):
            self._anchor_labels = ys.type(torch.LongTensor).to(self._get_device(device))
            self.last_anchor_components = None
            score, original_loss = super().fit(xs, ys, device, **kw)
            assert self.last_anchor_components is not None
            total_loss = original_loss + self._anchor_kl_detached
            raw = self.accelerator.unwrap_model(self.model) if self.accelerator else self.model
            raw._anchor_candidate_logits = None
            self._anchor_labels = None
            return score, total_loss
    return AnchoredProcessorEI


def repair_build_model(reference, **kw):
    from nets import build_model
    original = build_model(**dict(kw, training=False))
    model = attach_anchored_ccf(load_msra_baseline(original.model, reference))
    result = processor_type()(model, kw['training_params'], kw['training'])
    if kw['training']:
        for group in result.opt.optim.param_groups:
            group['params'] = [p for p in group['params'] if p.requires_grad]
        assert {id(p) for g in result.opt.optim.param_groups for p in g['params']} == {id(p) for p in model.ccf.parameters()}
    return result


def unit():
    report = cpu_unit()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(183)
        teacher = torch.randn(8, 4, requires_grad=True)
        candidate = (teacher.detach() + .4 * torch.randn(8, 4)).requires_grad_()
        loss = anchor_kl(candidate, teacher)
        grads = torch.autograd.grad(loss, (candidate, teacher), allow_unused=True)
        expected = (candidate.softmax(1)-teacher.detach().softmax(1))/8
        assert loss > 0 and torch.allclose(grads[0], expected, atol=1e-7, rtol=1e-5)
        assert grads[1] is None
        same = teacher.detach().clone().requires_grad_()
        zero = anchor_kl(same, teacher)
        grad = torch.autograd.grad(zero, same)[0]
        assert abs(float(zero.detach())) < 1e-6 and float(grad.norm()) < 1e-7
    report.update(KL_direction_base_to_new_verified=True, teacher_gradient_none=True,
                  KL_zero_at_equal_logits=True, KL_gradient_matches_analytic=True,
                  lambda_KL=1.0, temperature=1.0)
    return report
