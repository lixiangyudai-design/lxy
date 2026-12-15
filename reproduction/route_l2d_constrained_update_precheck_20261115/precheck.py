"""Fit-only finite-step constraint precheck. No optimizer or installed parameters."""
from pathlib import Path
from fractions import Fraction
from datetime import datetime, timezone
import csv, hashlib, json, time, sys
sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy.optimize import linprog, minimize, nnls
import torch
from torch.nn import functional as F

O = Path(__file__).resolve().parent
B = O.parent
P = B / 'route_l2d_candidate_conditioned_screen_20261115'
E = B / 'route_l2d_fit_protection_feasibility_20261115'
G = B / 'route_l2d_fit_protection_gradient_audit_20261115'
START = time.perf_counter()
READS = {}
EVENTS = []

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def reg(p, expected=None):
    p = Path(p)
    val = sha(p)
    if expected is not None:
        assert val == expected, f'SOURCE_HASH_MISMATCH: {p}'
    if p in READS:
        assert READS[p] == val
    READS[p] = val
    return p

def rj(p):
    return json.loads(reg(p).read_text(encoding='utf-8-sig'))

def rc(p):
    with reg(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def pin_manifest(p):
    out = {}
    for line in reg(p).read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        out[str(Path(name).resolve())] = digest
    return out

def check(p, pins):
    return reg(p, pins[str(Path(p).resolve())])

def wj(name, value):
    with (O / name).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

def wc(name, rows):
    assert rows, 'No empty deliverable'
    with (O / name).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def fp32_scores(x, theta):
    # Numerical affine contraction only; no module, backbone, labels or autograd.
    with torch.inference_mode():
        return F.linear(torch.from_numpy(x.astype(np.float32).copy()),
                        torch.from_numpy(theta[:8].astype(np.float32).copy()).reshape(1, 8),
                        torch.from_numpy(theta[8:].astype(np.float32).copy())).reshape(-1).numpy().copy()

def exact_step_bound(a, b, cap):
    capq = Fraction.from_float(float(cap))
    return all(abs(Fraction.from_float(float(x)) - Fraction.from_float(float(y))) <= capq
               for x, y in zip(a, b))

def main():
    pp = pin_manifest(P / 'SHA256SUMS.txt')
    ep = pin_manifest(E / 'SHA256SUMS.txt')
    gp = pin_manifest(G / 'SHA256SUMS.txt')
    c = rj(check(P / 'execution_protocol.json', pp))
    assert rj(check(E / 'review_receipt.json', ep))['B_exact_feasible_witness_verified']
    assert c['optimizer'] == {'name': 'Adam', 'lr': 0.001, 'weight_decay': 0.0}
    src = c['sources']
    def src_check(key):
        p = Path(src[key])
        return reg(p, c['source_SHA256'][str(p)])

    with np.load(src_check('prepared_training'), allow_pickle=False) as z:
        x = z['R1_inputs'].copy()
        gains = z['R1_gains'].astype(int)
        ids = z['R1_record_ids'].copy()
        source_ids = z['R2_record_ids'].copy()
        n109 = int(len(z['R2_gains']))
    with np.load(check(P / 'run/fit488_predictions.npz', pp), allow_pickle=False) as z:
        fit_ids = z['record_ids'].copy()
        y = z['labels'].copy()
        anchor = z['anchor_logits'].copy()
        candidate = z['candidate_logits'].copy()
        r2 = z['R2_logits'].copy()
        r2_scores = z['R2_score'].copy()
    assert len(fit_ids) == 488 and len(set(fit_ids)) == 488
    assert set(source_ids).issubset(set(fit_ids)) and n109 == 109
    assert x.shape == (26, 8) and x.dtype == np.float32 and len(set(ids)) == 26
    protected = {r['record_id'] for r in rc(src_check('protected_IDs')) if r['subset'] == 'fit488'}
    assert len(protected) == 454
    params_path = check(P / 'run/R2_parameters.csv', pp)
    rows = rc(params_path)
    assert [(r['name'], int(r['index'])) for r in rows] == [('decision.weight', i) for i in range(8)] + [('decision.bias', 0)]
    theta0 = np.array([float(r['value']) for r in rows], dtype=np.float32)
    reg(P / 'run/R2_terminal0200.pt', '65b25e6c893b1bc487999675648c984687fe63c54eb4f591f6ee4dcdf979599c')
    good_a = anchor.argmax(1) == y
    good_c = candidate.argmax(1) == y
    good_r = r2.argmax(1) == y
    must = np.array([good_r[i] or str(r) in protected for i, r in enumerate(fit_ids)])
    assert good_r.sum() == 454 and must.sum() == 459
    assert not np.any(must & ~good_a & ~good_c)
    constrained_ids = set(fit_ids[must & (good_a != good_c)])
    selected = np.array([str(r) in constrained_ids for r in ids])
    assert selected.sum() == 22
    X = x[selected]
    Y = gains[selected]
    RID = ids[selected]
    V = np.column_stack((X.astype(float), np.ones(22)))
    S = Y[:, None] * V
    raw0 = fp32_scores(X, theta0)
    indices = {str(r): i for i, r in enumerate(fit_ids)}
    assert np.array_equal(raw0, np.array([r2_scores[indices[str(r)]] for r in RID])), 'R2_SCORE_NOT_BITWISE_REPRODUCED'
    margin0 = raw0.astype(float) * Y
    missing = np.array([not good_r[indices[str(r)]] for r in RID])
    assert missing.sum() == 5 and (margin0[missing] < 0).all()
    stable = ~missing
    assert stable.sum() == 17 and (margin0[stable] > 0).all()
    margin = float(margin0[stable].min())
    assert margin > 0
    with np.load(check(G / 'fixed_state_gradient_vectors.npz', gp), allow_pickle=False) as z:
        gradient = z['R2__R2_TOTAL'].astype(float).copy()
    assert gradient.shape == (9,) and np.isfinite(gradient).all()

    # Protocol is immutable before any new LP/QP call.
    N = 200
    lr = c['optimizer']['lr']
    u = 2.0 ** -24
    gamma = (40 * u) / (1 - 40 * u)
    max_theta = np.abs(theta0.astype(float)) + N * lr
    reserve = gamma * (np.abs(V) @ max_theta)
    cast_reserve = 4 * u * (np.abs(theta0.astype(float)) + lr)
    zlimit = 1 - cast_reserve / lr
    protocol = dict(
        fixed_at_utc=datetime.now(timezone.utc).isoformat(),
        stage='DESIGN_AND_ZERO_UPDATE_PRECHECK_ONLY',
        reference='Saved R2 terminal0200, unchanged fixed action pair and 8D scaler',
        trainable_parameters=9, source_rows=109, source_ids=82,
        proposed_future_budget=dict(updates=N, seed=0, warm_start='R2 terminal0200',
            optimizer='Adam with fresh zero moments; historical moments not restored',
            learning_rate=lr, betas=[0.9, 0.999], epsilon=1e-8, weight_decay=0,
            objective='Unchanged R2 weighted softplus on all109 rows; no new loss term or source weight'),
        decision='score>0 adopts unchanged candidate; score<=0 retains anchor',
        fit_required_records=459, both_actions_correct=437, decision_constraints=22,
        currently_correct_constraints=17, recovery_constraints=5,
        numerical_target=dict(value=margin, definition='Minimum POSITIVE signed R2 margin among the17 already-correct constrained fit records',
            meaning='One inherited fit-only safety margin, not a tuned inference threshold or proof all possible margins are necessary'),
        constraints='For17 correct: signed score>=m. For5 missing at step t: signed score>=m0+(t/200)*(m-m0). Five are explicitly not protected-correct during recovery.',
        proposed_step='Adam proposes; Euclidean QP projects the9D delta subject to scheduled score halfspaces and coordinate trust cap equal existing lr=0.001. One accepted projected move counts as one update.',
        precision_guard=dict(FP32_u=u, gamma_40=gamma, absolute_score_guard=reserve.tolist(),
            purpose='Conservative fixed-box arithmetic reserve for FP32 contraction and parameter casting, independently check actual FP32 inequalities; no relaxed accept tolerance'),
        numeric_solver=dict(LP='HiGHS feasibility tolerance1e-9', QP='SLSQP analytic Jacobian, ftol1e-12,maxiter500',
            solver_tolerances_are_not_decision_tolerances=True),
        precheck_calls=['One minimum-radius terminal feasibility LP', 'If budget reachable, one first-step feasibility LP', 'If first step feasible, one nearest-proposal QP'],
        finite_step_stop='If trust-box or actualFP32 scheduled signs/margins fail, stop; do not raise lr, relax constraints or add iterations/attempts',
        future_moments='Carry fresh Adam moments from ordinary R2 objective across accepted steps; projection changes parameter delta only. Projection may cause loss increase during recovery.',
        future_terminal_evaluation='No internal labels used in training. Only after fixed terminal: original fit/internal protection contract, internal correct>=116 AND all saved R2-correct internal IDs retained, and internal mAP/mAUC not below saved R2; any failure leaves R2 in place.',
        historical_contract='Original full metric/class recall/ID floors remain binding; safety margins do not replace mAP or class-level checks',
        mechanism_claim='A continuation with more updates alone cannot prove benefit of constraints; causal attribution would require a same-budget control, not automatically authorized or run here',
        no_training=True, no_parameter_installation=True, no_optimizer_instance=True,
        no_autograd=True, no_original_model_forward=True, no_internal122_arrays=True,
        no_new_classification_metrics=True, no_DEV79=True, no_Test=True, no_auto_followup=True)
    wj('constrained_update_protocol.json', protocol)
    result = dict(stage='ZERO_UPDATE_PRECHECK', min_inherited_positive_margin=margin,
        original_R2_scores_bitwise_reproduced=True, constraints=22,
        missing=5, already_correct=17, LP_calls=0, QP_calls=0)
    opts = {'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9}
    # Necessary terminal displacement for the inherited margin PLUS stated numerical guard.
    Aub = np.vstack((np.column_stack((-S, np.zeros(22))),
                     np.column_stack((np.eye(9), -np.ones(9))),
                     np.column_stack((-np.eye(9), -np.ones(9)))))
    bub = np.r_[-(margin + reserve), theta0.astype(float), -theta0.astype(float)]
    lp = linprog(np.r_[np.zeros(9), 1.0], A_ub=Aub, b_ub=bub,
                 bounds=[(None, None)] * 9 + [(0, None)], method='highs', options=opts)
    result['LP_calls'] += 1
    result['terminal_LP_status'] = int(lp.status)
    rows_out = []
    if not lp.success:
        result.update(state='STOP_TERMINAL_FEASIBILITY_UNRESOLVED', solver_message=lp.message)
    else:
        endpoint = lp.x[:9]
        endpoint32 = endpoint.astype(np.float32)
        rmin = float(lp.x[9])
        end_margin32 = Y * fp32_scores(X, endpoint32).astype(float)
        actual_cap_ok = exact_step_bound(endpoint32, theta0, N * lr)
        end_ok = bool((end_margin32 >= margin).all())
        result.update(terminal_min_radius_with_guard=rmin, terminal_total_coordinate_cap=N*lr,
            min_required_average_coordinate_move=rmin/N,
            terminal_FP32_margin_check=end_ok, terminal_FP32_min_signed_margin=float(end_margin32.min()),
            terminal_FP32_coordinate_budget_pass=actual_cap_ok,
            endpoint_role='Algebraic feasibility witness only. Not a checkpoint, not deployed or evaluated.')
        for i, rid in enumerate(RID):
            rows_out.append(dict(record_id=str(rid), required_action='ADOPT' if Y[i] == 1 else 'KEEP',
                recovery_case=bool(missing[i]), R2_signed_margin=float(margin0[i]),
                terminal_target_margin=margin, roundoff_reserve=float(reserve[i]),
                witness_FP32_signed_margin=float(end_margin32[i])))
        if not actual_cap_ok or not end_ok:
            result['state'] = 'STOP_FIXED_BUDGET_OR_FP32_TERMINAL_CHECK_FAILED'
        else:
            # Independently verify every fixed scheduled point on this existence path.
            path_checks = []
            for step in range(1, N+1):
                rhs = np.where(stable, margin, margin0 + (step/N)*(margin-margin0))
                point = (theta0.astype(float)+(step/N)*(endpoint-theta0.astype(float))).astype(np.float32)
                got = Y * fp32_scores(X, point).astype(float)
                path_checks.append(dict(schedule_step=step, numerical_margin_check=bool((got >= rhs).all()),
                    min_scheduled_slack=float((got-rhs).min())))
            wc('existence_path_numerical_checks.csv', path_checks)
            result['all200_witness_path_scheduled_FP32_checks_passed'] = all(q['numerical_margin_check'] for q in path_checks)
            rhs1 = np.where(stable, margin, margin0+(margin-margin0)/N)
            A1 = S * lr
            b1 = rhs1 + reserve - S @ theta0.astype(float)
            flp = linprog(np.zeros(9), A_ub=-A1, b_ub=-b1,
                          bounds=list(zip(-zlimit, zlimit)), method='highs', options=opts)
            result['LP_calls'] += 1
            result['first_step_feasible_status'] = int(flp.status)
            if not flp.success:
                result.update(state='STOP_FIRST_FIXED_STEP_INFEASIBLE', first_step_solver_message=flp.message)
            else:
                # Analytic first Adam proposal with reset moments. No optimizer created.
                adam_delta = -lr * gradient / (np.abs(gradient) + 1e-8)
                target = adam_delta / lr
                qp = minimize(lambda z: .5*np.dot(z-target,z-target), flp.x,
                    jac=lambda z: z-target, method='SLSQP',
                    bounds=list(zip(-zlimit,zlimit)),
                    constraints=[dict(type='ineq', fun=lambda z: A1@z-b1, jac=lambda z: A1)],
                    options={'ftol':1e-12,'maxiter':500})
                result['QP_calls'] += 1
                point = (theta0.astype(float)+lr*qp.x).astype(np.float32)
                got = Y * fp32_scores(X,point).astype(float)
                actual_step = point.astype(float)-theta0.astype(float)
                constraints_ok = bool((got >= rhs1).all())
                cap_ok = exact_step_bound(point, theta0, lr)
                # Stationarity check independent of SLSQP's success flag.
                fullA = np.vstack((A1, np.eye(9), -np.eye(9)))
                fullb = np.r_[b1, -zlimit, -zlimit]
                slack = fullA @ qp.x-fullb
                active = np.flatnonzero(slack <= 1e-7)
                stationarity = qp.x-target
                lam, residual = nnls(fullA[active].T, stationarity) if len(active) else (np.zeros(0), np.linalg.norm(stationarity))
                result.update(first_QP_solver_success=bool(qp.success), first_QP_message=qp.message,
                    first_QP_iterations=int(qp.nit), first_QP_stationarity_residual=float(residual),
                    first_QP_min_double_slack=float(slack.min()),
                    first_FP32_scheduled_constraints_passed=constraints_ok,
                    first_FP32_coordinate_step_cap_passed=cap_ok,
                    first_actual_delta_L2=float(np.linalg.norm(actual_step)),
                    first_actual_delta_Linf=float(np.max(np.abs(actual_step))),
                    native_Adam_proposal_L2=float(np.linalg.norm(adam_delta)),
                    native_Adam_proposal_Linf=float(np.max(np.abs(adam_delta))),
                    projection_change_L2=float(np.linalg.norm(actual_step-adam_delta)),
                    R2_objective_first_order_change=float(gradient@actual_step),
                    first_recovery_cases_still_wrong=int((got[missing] < 0).sum()),
                    gradients_reused_from='Pinned R2__R2_TOTAL gradient cache; no new autodiff')
                for i, row in enumerate(rows_out):
                    row.update(first_step_target=float(rhs1[i]), scratch_first_step_FP32_signed_margin=float(got[i]),
                        first_step_scheduled_pass=bool(got[i]>=rhs1[i]),
                        first_step_delta_signed_margin=float(got[i]-margin0[i]))
                pass_all = bool(qp.success and constraints_ok and cap_ok and residual <= 1e-6
                    and result['all200_witness_path_scheduled_FP32_checks_passed'])
                result['state'] = 'PASS_FIXED_PROTOCOL_ZERO_UPDATE_PRECHECK' if pass_all else 'STOP_FIRST_STEP_NUMERICAL_OR_SOLVER_CHECK_FAILED'
    if rows_out:
        wc('case_constraint_precheck.csv', rows_out)
    result.update(applied_updates=0, optimizers_created=0, model_parameters_installed=0,
        new_classification_metrics=0, internal116_preservation='NOT_TESTED', mAP_protection='NOT_TESTED',
        original_training_protection_now_passed=False,
        does_not_certify_entire_future_training_trajectory=True)
    wj('precheck_receipt.json', result)
    assert all(sha(p) == sh for p, sh in READS.items())
    wc('source_manifest.csv', [dict(path=str(p), SHA256_before=sh, SHA256_after=sha(p), unchanged=True) for p,sh in READS.items()])
    wj('execution_log.json', dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.perf_counter()-START, command=f'D:/python/python.exe {__file__}',
        inputs_read=[str(p) for p in READS], numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__,
        LP_calls=result['LP_calls'], QP_calls=result['QP_calls'],
        affine_numerical_checks='22 existing fit rows, R2 reference and scratch algebraic witnesses only',
        original_model_forward=0, optimizers=0, autograd=0, updates=0, trained_checkpoints_written=0,
        internal122_array_read=False, DEV79=False, Test=False, GPU=False, no_auto_followup=True))
    print(json.dumps(result, ensure_ascii=True, indent=2))

if __name__ == '__main__':
    main()
