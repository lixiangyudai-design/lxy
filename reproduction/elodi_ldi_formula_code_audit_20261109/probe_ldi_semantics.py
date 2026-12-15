"""CPU synthetic formula/code audit. No model, optimizer, backward, or training.

Only AST-extracted author loss classes and EnsModel are executed. The author
training entry point is never imported. The mathematical reference is a probe,
not an approved training implementation or hyperparameter configuration.
"""
import ast
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

H = Path(__file__).resolve().parent
R = H.parent
READ = {}


def read(path):
    data = path.read_bytes()
    READ[str(path)] = hashlib.sha256(data).hexdigest()
    return data


def author_classes(path, names):
    tree = ast.parse(read(path).decode("utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
    assert len(nodes) == len(names)
    scope = dict(torch=torch, nn=nn, F=F)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


def reference(s, t, *, k=None, margin=0.0, exclude_gt=False, y=None):
    # Class-mean, matching the core's reduction convention, not paper class-sum.
    d = (s - t.detach()).abs().sub(margin).clamp_min(0).square()
    if exclude_gt:
        d = d * (1 - F.one_hot(y, s.shape[1]))
    if k is not None:
        idx = s.argsort(dim=1, descending=True)[:, :k]
        d = d.gather(1, idx)
    return d.mean(1)


def save(name, data):
    with (H / name).open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    cls = author_classes(H / "author_ConstrainedUpgrade_losses.py",
                         {"LogitsInhibitionLoss", "FocalDistillationLoss"})
    LI = cls["LogitsInhibitionLoss"]
    FD = cls["FocalDistillationLoss"]
    EN = author_classes(H / "author_ConstrainedUpgrade_networks_utils.py", {"EnsModel"})["EnsModel"]
    dtype = torch.float64
    s = torch.tensor([[4., 3., 2., 1.], [0., 3., 2., 1.],
                      [1., 2., 4., 3.], [2., 0., 1., 4.],
                      [2., 4., 0., 1.]], dtype=dtype)
    t = s - torch.tensor([[.1, .2, .3, .4], [.3, .1, .5, .2],
                          [.4, .6, .2, .1], [.9, .7, .5, .3],
                          [.11, .22, .33, .44]], dtype=dtype)
    y = torch.tensor([0, 1, 2, 3, 1])
    tests = []

    def add(name, status, **kw):
        tests.append(dict(test=name, status=status, **kw))

    a = LI(p=2, margin=0, reduction="none")(s, t, y)
    expected = reference(s, t)
    assert a.shape == (5,) and torch.allclose(a, expected, atol=1e-15, rtol=1e-14)
    add("all_classes_MSE", "PASS", author_shape=list(a.shape), max_error=float((a-expected).abs().max()))

    for k in [1, 2, 4]:  # Fixed semantic cases, not a training/configuration search.
        out = LI(p=2, margin=0, compute_topk=k, reduction="none")(s, t, y)
        wanted = reference(s, t, k=k)
        assert out.shape == (5, 4)
        assert torch.allclose(out.mean(), expected.mean(), atol=1e-15, rtol=1e-14)
        add("author_topk_"+str(k), "SEMANTIC_FAILURE_CONFIRMED", author_shape=list(out.shape),
            required_shape=[5], author_final_mean=float(out.mean()),
            corrected_math_mean=float(wanted.mean()),
            equals_full_class_mean=True)

    # Same four-class data, including B=1: corrected gather is per-record.
    for batch in [1, 5]:
        all_k = reference(s[:batch], t[:batch], k=4)
        assert torch.allclose(all_k, reference(s[:batch], t[:batch]), atol=1e-15, rtol=1e-14)
    add("four_class_top4_is_all_classes", "PASS", novel_selectivity=False)

    # Correctness weighting outside the core: author [B,1] * [B] -> [B,B].
    small_s = torch.tensor([[2., 0., 0., 0.], [1., 2., 0., 0.]], dtype=dtype)
    small_t = torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 0.]], dtype=dtype)
    small_y = torch.tensor([0, 1])
    per = LI(p=2, margin=0)(small_s, small_t, small_y)
    mask = small_t.argmax(1).eq(small_y).to(dtype)
    wrapper = FD(fd_alpha=0, fd_beta=1, focus_type="old_correct",
                 distillation_type="li", li_margin=0)
    wrong = wrapper(small_s, small_t, small_y, None, None)
    right = (per * mask).mean()
    # Author clamp floor adds tiny constants to unchanged coordinates.
    assert abs(float(wrong)-.375)<1e-13 and abs(float(right)-.125)<1e-13
    add("correctness_weight_broadcast", "SEMANTIC_FAILURE_CONFIRMED",
        author=float(wrong), intended=float(right), weights_shape=[2,1], per_loss_shape=[2])
    allpass = FD(focus_type="all_pass", distillation_type="li", li_margin=0)
    assert torch.allclose(allpass(s,t,y,None,None), expected.mean())
    add("all_pass_wrapper", "PASS", broadcast_issue_not_applicable=True)

    # CLI default excludes ground truth, unlike the core class default.
    same_competitors = torch.tensor([[2., 1., 0., -1.]], dtype=dtype)
    lowered_true = torch.tensor([[.5, 1., 0., -1.]], dtype=dtype)
    yy = torch.tensor([0])
    ignored = LI(p=2, margin=0, exclude_gt=True)(lowered_true,same_competitors,yy)
    assert ignored.item() <= 1e-14 and lowered_true.argmax(1).item() != 0
    add("exclude_gt_allows_unpenalized_true_score_drop", "LIMITATION_CONFIRMED",
        loss=float(ignored), teacher_prediction=0, student_prediction=1)

    # The code's margin is a displacement tolerance, not a class separation.
    old = torch.tensor([[1., .9, -1., -2.]], dtype=dtype)
    new = torch.tensor([[.89, 1.01, -1., -2.]], dtype=dtype)
    dead = LI(p=2, margin=.2)(new, old, yy)
    assert old.argmax().item()==0 and new.argmax().item()==1 and dead.item()<=1.01e-14
    add("displacement_tolerance_allows_negative_flip", "LIMITATION_CONFIRMED",
        tolerance=.2, teacher_margin=.1, max_displacement=.11, loss=float(dead))

    shift = old + 2
    kl = F.kl_div(F.log_softmax(shift,1), F.softmax(old,1), reduction="batchmean")
    raw = LI(p=2,margin=0)(shift,old,yy)
    assert abs(kl.item())<1e-14 and raw.item()==4
    add("common_logit_shift", "DIFFERENCE_CONFIRMED", same_probabilities=True,
        KL=float(kl), raw_LDI=float(raw), implication="LDI also constrains probability-irrelevant common shifts")

    # At margin 0 with no topk, LDI is MSE on residual logits z-z0.
    delta = s-t
    assert torch.allclose(a,delta.square().mean(1),atol=1e-15,rtol=1e-14)
    initial = LI(p=2,margin=0)(t,t,y)
    add("residual_interface", "PASS", shape=[5,4], parameters=0,
        exact_MSE_on_output_delta=True, initial_author_floor=float(initial.max()),
        initial_mathematical_loss=0., teacher_detach_required_at_boundary=True)

    # Finite difference only: derivative wrt s of mean squared logits is 2delta/C.
    eps=1e-6;plus=s.clone();minus=s.clone();plus[0,0]+=eps;minus[0,0]-=eps
    numerical=(LI(p=2,margin=0)(plus,t,y)[0]-LI(p=2,margin=0)(minus,t,y)[0])/(2*eps)
    analytical=2*(s[0,0]-t[0,0])/4
    assert abs(float(numerical-analytical))<1e-9
    add("finite_difference_derivative", "PASS", numerical=float(numerical),analytical=float(analytical),
        backward_executed=False)

    # Tolerance implementation has 1e-7 floor, not exact paper zero.
    add("zero_floor", "IMPLEMENTATION_DIFFERENCE", value=float(initial.max()), gradient_expected_zero=True)

    # Equal-weight ensemble is the paper case; custom first weight is not applied.
    class Constant(nn.Module):
        def __init__(self,value): super().__init__();self.value=value
        def forward(self,x): return torch.full_like(x,self.value)
    def modules():return nn.ModuleList([Constant(1.), Constant(3.)])
    x=torch.zeros(1,4,dtype=dtype)
    uniform=EN(modules())(x)
    unequal=EN(modules(),[2,1])(x)
    assert torch.equal(uniform,torch.full_like(x,2.))
    assert torch.allclose(unequal,torch.full_like(x,4/3))
    add("ensemble_uniform", "PASS", arithmetic_logit_mean=2.)
    add("ensemble_custom_first_weight", "OPTIONAL_PATH_FAILURE_CONFIRMED", author=float(unequal[0,0]),
        intended=5/3, equal_weight_path_affected=False)

    # Absolute bounded perturbation can imply class preservation; LDI is not it.
    add("hard_bound_logic", "ANALYTIC_ONLY", statement="If all four abs(delta_c)<=epsilon and teacher true-class margin>2epsilon, argmax is preserved. An averaged soft penalty enforces neither hypothesis.",
        not_a_new_training_method=True)

    # Verify downloaded sources against previously pinned author git tree blobs.
    tree_path=R/'module3_negative_flip_methods_review_20261109/PCT_author_tree_REFERENCE_ONLY.json'
    tree=json.loads(read(tree_path))
    refs={r['path']:r['sha'] for r in tree['tree'] if r['type']=='blob'}
    for original in ['ConstrainedUpgrade/losses.py','ConstrainedUpgrade/train.py',
                     'ConstrainedUpgrade/ensemble.py','ConstrainedUpgrade/networks/utils.py','README.md']:
        data=read(H/('author_'+original.replace('/','_')))
        git_blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        assert git_blob==refs[original],original
    add("pinned_author_git_blobs", "PASS", commit=tree['sha'],files=5)

    # Historical current interface is inspected as text; do not import it.
    for name in ['max_readout.py','pct_correct_protection.py','protocol.json',
                 'independent_verification.json','PCT正确样本保护单组实验报告.md']:
        read(R/'pct_correct_preservation_run_20261109'/name)
    for path,digest in READ.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    save('synthetic_probe_results.json',dict(torch=torch.__version__,device='cpu',
        dtype='float64',tests=tests,trained=False,backward=False,optimizer_created=False,
        EI_forward=False,real_prediction_metrics=False,Test=False,inputs_unchanged=True))
    with (H/'synthetic_probe_summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['test','status','details']);w.writeheader()
        for r in tests:w.writerow(dict(test=r['test'],status=r['status'],details=json.dumps({k:v for k,v in r.items() if k not in ['test','status']},ensure_ascii=False)))
    save('probe_input_SHA256.json',READ)
    print(json.dumps(dict(state='AUDIT_COMPLETED',tests=len(tests),author_failures=[x['test'] for x in tests if 'FAILURE' in x['status']],parameters_added=0,training=False)))


if __name__ == '__main__':main()
