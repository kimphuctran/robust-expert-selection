#!/usr/bin/env python3
"""Two-context shared-budget risk--coverage frontiers with saddle checks."""
from pathlib import Path
import csv
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, brentq, linprog, minimize
from scipy.special import logsumexp, rel_entr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
P_CONTEXT = np.array([0.5, 0.5])
ERRORS = np.array([0.3, 0.4])
EPS_CONTEXT = 0.03
EPS_MECHANISM = 0.08
LOSSES = np.array([-0.5, 0.0, 0.5])
CLASSES = {
    'singleton': np.array([0.02, 0.16]),
    'disagreement': np.array([0.05, 0.20]),
    'full_coupling': np.array([0.30, 0.40]),
}


def binary_kl(q, p):
    return float(rel_entr([q, 1-q], [p, 1-p]).sum())


QLOW = brentq(lambda q: binary_kl(q, .5)-EPS_CONTEXT, 1e-12, .5)
QENDPOINTS = np.array([[QLOW, 1-QLOW], [1-QLOW, QLOW]])


def reference(a):
    return np.stack([1-2*ERRORS+a, 2*(ERRORS-a), a], axis=1)


def tilted_quantities(s, eta, p):
    logs = np.where(p > 0, np.log(np.maximum(p, 1e-300)), -np.inf)
    logweights = logs + np.asarray(s)[:, None]*LOSSES[None, :]/eta
    partition = logsumexp(logweights, axis=1)
    q = np.exp(logweights-partition[:, None])
    means = q @ LOSSES
    divergence = (np.asarray(s)/eta)*means-partition
    return eta*partition, means, divergence, q


def route_risk_primal(s, p):
    """Independent target-law maximisation for a fixed contextual route."""
    mask = p > 0
    contexts, outcomes = np.nonzero(mask)
    p_vector = p[mask]
    loss_vector = np.asarray(s)[contexts]*LOSSES[outcomes]
    dimension = len(p_vector)
    context_matrix = np.stack([(contexts == c).astype(float) for c in range(2)])
    initial = P_CONTEXT[contexts]*p_vector

    def divergence(r):
        marginal = context_matrix @ r
        return float(rel_entr(r, marginal[contexts]*p_vector).sum())

    def gradient(r):
        marginal = context_matrix @ r
        return np.log(r/(marginal[contexts]*p_vector))

    constraints = [
        LinearConstraint(np.ones((1, dimension)), [1], [1]),
        LinearConstraint(context_matrix[0], QLOW, 1-QLOW),
        {'type': 'ineq', 'fun': lambda r: EPS_MECHANISM-divergence(r),
         'jac': lambda r: -gradient(r)},
    ]
    candidates=[]
    for context in [P_CONTEXT, *QENDPOINTS]:
        start=context[contexts]*p_vector
        candidate = minimize(lambda r: -float(r@loss_vector), start,
                             jac=lambda r: -loss_vector, method='SLSQP',
                             bounds=Bounds(np.full(dimension, 1e-12), np.ones(dimension)),
                             constraints=constraints,
                             options={'ftol': 1e-12, 'maxiter': 1000})
        if (divergence(candidate.x) <= EPS_MECHANISM+1e-8 and
            abs(candidate.x.sum()-1) < 1e-8 and
            QLOW-1e-8 <= (context_matrix@candidate.x)[0] <= 1-QLOW+1e-8):
            candidates.append(candidate)
    if not candidates:
        raise ArithmeticError('No feasible independent primal target was found.')
    best=min(candidates,key=lambda x:x.fun)
    successful=[x for x in candidates if x.success and x.fun <= best.fun+1e-9]
    result=min(successful,key=lambda x:x.fun) if successful else best
    r = np.zeros_like(p)
    r[mask] = result.x
    return result, r, divergence(result.x)


def frontier(kappa, p, initial=None):
    # x = (s_1, s_2, eta, epigraph). Symmetry makes equal expert mixing optimal.
    s0 = np.full(2, max(float(kappa), .5))
    phi0 = tilted_quantities(s0, .4, p)[0]
    x0 = np.r_[s0, .4, np.max(QENDPOINTS@phi0)]
    if initial is not None:
        x0 = initial.copy()
        x0[:2] = np.maximum(x0[:2], kappa)
        x0[3] = np.max(QENDPOINTS @ tilted_quantities(x0[:2], x0[2], p)[0])

    def constraints(x):
        phi = tilted_quantities(x[:2], x[2], p)[0]
        return x[3] - QENDPOINTS @ phi

    def jacobian(x):
        _, means, divergence, _ = tilted_quantities(x[:2], x[2], p)
        return np.column_stack([-QENDPOINTS*means,
                                QENDPOINTS@divergence, np.ones(2)])

    result = minimize(lambda x: EPS_MECHANISM*x[2]+x[3], x0,
                      jac=lambda x: np.array([0., 0., EPS_MECHANISM, 1.]),
                      method='SLSQP',
                      bounds=Bounds([0, 0, 1e-9, -1.], [1, 1, 10., 1.]),
                      constraints=[
                          LinearConstraint(np.column_stack([QENDPOINTS, np.zeros((2,2))]),
                                           np.full(2,kappa), np.full(2,np.inf)),
                          {'type':'ineq', 'fun':constraints, 'jac':jacobian},
                      ], options={'ftol': 1e-11, 'maxiter':1000})
    if not result.success:
        raise ArithmeticError((kappa, result.message, result.x))
    s, eta = result.x[:2], result.x[2]
    phi, means, divergence, qconditional = tilted_quantities(s, eta, p)
    endpoint_weights = np.maximum(0, result.multipliers[-2:])
    endpoint_weights /= endpoint_weights.sum()
    context = endpoint_weights @ QENDPOINTS
    # Repair small residuals into the ambiguity set using convexity of KL.
    mechanism = float(context @ divergence)
    shrink = min(1.0, (EPS_MECHANISM-2e-12)/max(mechanism, 1e-300))
    qconditional = shrink*qconditional+(1-shrink)*p
    joint = context[:, None]*qconditional
    conditional_cost = float(sum(context[c]*rel_entr(qconditional[c],p[c]).sum() for c in range(2)))
    payoff_gradient = joint @ LOSSES
    lower = linprog(payoff_gradient, A_ub=-QENDPOINTS,
                    b_ub=np.full(2,-kappa), bounds=[(0,1),(0,1)], method='highs')
    assert lower.success
    independent, independent_joint, independent_cost = route_risk_primal(s, p)
    primal_risk = float(np.sum(independent_joint*s[:,None]*LOSSES[None,:]))
    upper = float(eta*EPS_MECHANISM + max(QENDPOINTS@phi))
    saddle_lower = float(lower.fun)
    coverage = float(np.min(QENDPOINTS@s))
    residual = max(0., kappa-coverage, conditional_cost-EPS_MECHANISM,
                   binary_kl(context[0],.5)-EPS_CONTEXT)
    return result.x, {
        'kappa': float(kappa), 'value': upper,
        's1': float(s[0]), 's2': float(s[1]), 'coverage': coverage,
        'eta': float(eta), 'adversarial_q1': float(context[0]),
        'adversarial_mechanism_kl': conditional_cost,
        'saddle_lower_bound': saddle_lower,
        'saddle_gap': upper-saddle_lower,
        'independent_primal_risk': primal_risk,
        'primal_dual_gap': upper-primal_risk,
        'independent_primal_mechanism_kl': independent_cost,
        'independent_primal_success': bool(independent.success),
        'constraint_violation': residual,
        'target': joint.tolist(),
        'independent_target': independent_joint.tolist(),
    }


def main():
    OUT.mkdir(exist_ok=True)
    records=[]
    for name, a in CLASSES.items():
        p = reference(a)
        last = None
        for kappa in np.linspace(0,1,41):
            if name == 'full_coupling' and kappa == 0:
                # This class admits a neutralising target at the chosen radii.
                q = QENDPOINTS[0]
                neutraliser = np.tile([.5,0,.5], (2,1))
                d = np.array([rel_entr(neutraliser[c],p[c]).sum() for c in range(2)])
                assert q@d < EPS_MECHANISM
                row={'kappa':0.,'value':0.,'s1':0.,'s2':0.,'coverage':0.,'eta':0.,
                     'adversarial_q1':float(q[0]),'adversarial_mechanism_kl':float(q@d),
                     'saddle_lower_bound':0.,'saddle_gap':0.,'independent_primal_risk':0.,
                     'primal_dual_gap':0.,'independent_primal_mechanism_kl':float(q@d),
                     'independent_primal_success':True,'constraint_violation':0.,
                     'target':(q[:,None]*neutraliser).tolist(),
                     'independent_target':(q[:,None]*neutraliser).tolist()}
            else:
                last, row=frontier(float(kappa),p,last)
            records.append({'reference_class':name, **row})
        print('Completed frontier',name, flush=True)
    with (OUT/'risk_coverage_frontiers.csv').open('w',newline='') as stream:
        keys=[key for key in records[0] if key not in ['target','independent_target']]
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        writer.writerows({key:r[key] for key in keys} for r in records)
    (OUT/'risk_coverage_witnesses.json').write_text(json.dumps(records,indent=2)+'\n')
    summary={
        'reference_context':P_CONTEXT.tolist(),'context_errors':ERRORS.tolist(),
        'radii':[EPS_CONTEXT,EPS_MECHANISM],
        'context_probability_interval':[QLOW,1-QLOW],
        'reference_intersections':{key:value.tolist() for key,value in CLASSES.items()},
        'reference_class_definitions':{
            'singleton':'Fixed a=(0.02,0.16)',
            'disagreement':'Fixed contextwise marginals with a_c in [0,A_c], A=(0.05,0.20); disagreement lower bounds (0.50,0.40)',
            'full_coupling':'Fixed contextwise marginals with a_c in [0,e_c]'},
        'coverage_grid':np.linspace(0,1,41).tolist(),
        'maximum_absolute_saddle_gap':max(abs(r['saddle_gap']) for r in records),
        'minimum_signed_saddle_gap':min(r['saddle_gap'] for r in records),
        'maximum_signed_saddle_gap':max(r['saddle_gap'] for r in records),
        'maximum_primal_dual_gap':max(abs(r['primal_dual_gap']) for r in records),
        'maximum_constraint_violation':max(r['constraint_violation'] for r in records),
        'all_primal_optimisations_succeeded':all(r['independent_primal_success'] for r in records),
        'selected_points':[r for r in records if r['kappa'] in [0.,.5,1.]],
    }
    (OUT/'risk_coverage_protocol.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    assert summary['maximum_absolute_saddle_gap'] < 2e-6
    assert summary['maximum_primal_dual_gap'] < 2e-7
    assert summary['maximum_constraint_violation'] < 1e-9


if __name__=='__main__':
    main()
