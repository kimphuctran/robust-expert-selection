"""Finite-sample certificates for binary paired loss under two KL budgets.

The context map and frozen policies must be independent of the audit. On one
simultaneous binomial-confidence event, every randomized context gate is covered.
Conditional costs are -1 or +1. Classical Clopper--Pearson bounds supply the
reference confidence region; they are not claimed as a new statistical method.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import beta


def cp_intervals(context_counts, plus_counts, conditional_counts, delta=.05):
    """Marginal two-sided intervals and conditional one-sided upper endpoints."""
    k = np.asarray(context_counts, dtype=int)
    h = np.asarray(plus_counts, dtype=int)
    n = np.asarray(conditional_counts, dtype=int)
    if k.ndim != 1 or k.shape != h.shape or h.shape != n.shape:
        raise ValueError('Counts must be aligned one-dimensional arrays')
    if np.any(k < 0) or np.any(h < 0) or np.any(n < h) or not 0 < delta < 1:
        raise ValueError('Invalid counts or confidence level')
    m, total = len(k), int(k.sum())
    if total == 0:
        lo, hi = np.zeros(m), np.ones(m)
    else:
        tail = delta / (4 * m)
        lo = np.array([0. if x == 0 else beta.ppf(tail, x, total-x+1) for x in k])
        hi = np.array([1. if x == total else beta.ppf(1-tail, x+1, total-x) for x in k])
    tail = delta / (2 * m)
    upper = np.array([1. if nn == 0 or hh == nn else beta.ppf(1-tail, hh+1, nn-hh)
                      for hh, nn in zip(h, n)])
    return lo, hi, upper


def maximize_box_simplex(scores, lower, upper):
    """Exact linear maximizer over a simplex intersected with coordinate bounds."""
    scores, lower, upper = map(lambda x: np.asarray(x, float), (scores, lower, upper))
    if scores.shape != lower.shape or lower.shape != upper.shape:
        raise ValueError('Array shapes differ')
    if np.any(lower < 0) or np.any(upper < lower) or lower.sum() > 1+1e-10 or upper.sum() < 1-1e-10:
        raise ValueError('Empty box-simplex intersection')
    p = lower.copy()
    left = 1. - p.sum()
    for c in np.argsort(-scores, kind='stable'):
        extra = min(left, upper[c]-p[c])
        p[c] += extra
        left -= extra
        if left < 1e-14:
            break
    if abs(p.sum()-1) > 1e-9:
        raise ArithmeticError('Simplex allocation failed')
    return p


def log_mass(p):
    out = np.full_like(np.asarray(p, float), -np.inf)
    np.log(p, out=out, where=np.asarray(p) > 0)
    return out


def audit_dual_value_grad(r, lower, upper, u_upper, ec, em, log_eta, log_lam):
    """Valid upper bound and an envelope subgradient, including gate coordinates."""
    r = np.asarray(r, float)
    u = np.asarray(u_upper, float)
    eta, lam = np.exp(log_eta), np.exp(log_lam)
    pc = np.column_stack((1-u, u))
    z = np.array([-1., 1.])
    x = log_mass(pc) + r[:, None]*z/lam
    log_mc = logsumexp(x, axis=1)
    cond = np.exp(x-log_mc[:, None])
    mean = cond@z
    p = maximize_box_simplex(log_mc, lower, upper)
    a = log_mass(p) + lam/eta*log_mc
    log_norm = logsumexp(a)
    q = np.exp(a-log_norm)
    f = eta*ec + lam*em + eta*log_norm
    # Exponential-tilt identities remain well defined at structural zeros.
    context_kl = float(q@(lam/eta*log_mc-log_norm))
    conditional_kl = r/lam*mean-log_mc
    grad = np.r_[q*mean, eta*(ec-context_kl), lam*(em-q@conditional_kl)]
    return float(f), grad


def risk_upper(r, lower, upper, u_upper, ec=.03, em=.01, return_details=False):
    r = np.asarray(r, float)
    if np.any(r < 0) or np.any(r > 1):
        raise ValueError('A gate must lie in [0,1]^m')
    if np.max(np.abs(r)) == 0:
        return (0., {'eta': 0., 'lambda': 0., 'success': True}) if return_details else 0.
    def fun(x):
        f, g = audit_dual_value_grad(r, lower, upper, u_upper, ec, em, *x)
        return f, g[-2:]
    starts = [(-1.,-1.), (-2.5,-2.5), (0.,0.), (-1.,-3.), (1.,-1.)]
    sols = [minimize(fun, s, jac=True, method='L-BFGS-B', bounds=[(-14,8)]*2,
                    options={'maxiter':300,'ftol':1e-13,'gtol':1e-8}) for s in starts]
    best = min(sols, key=lambda s:s.fun)
    # Every evaluated dual point is an upper bound. Optimization need not be
    # globally optimal for validity; this buffer only covers floating precision.
    bound = float(best.fun)+1e-10
    details = {'eta':float(np.exp(best.x[0])), 'lambda':float(np.exp(best.x[1])),
               'success':bool(best.success)}
    return (bound, details) if return_details else bound


def coverage_lower_and_subgradient(r, lower, upper, ec=.03):
    r = np.asarray(r, float)
    if np.ptp(r) < 1e-14:
        return float(r[0]), maximize_box_simplex(-r, lower, upper)
    def negative_bound(log_eta):
        eta = np.exp(log_eta)
        p = maximize_box_simplex(-r, lower, upper)
        return float(eta*ec + eta*logsumexp(log_mass(p)-r/eta))
    sol = minimize_scalar(negative_bound, bounds=(-14,12), method='bounded',
                          options={'xatol':1e-9})
    eta=np.exp(sol.x)
    p=maximize_box_simplex(-r, lower, upper)
    a=log_mass(p)-r/eta
    q=np.exp(a-logsumexp(a))
    return max(0., -float(sol.fun)-1e-10),q


def coverage_lower(r, lower, upper, ec=.03):
    return coverage_lower_and_subgradient(r,lower,upper,ec)[0]


def solve_audited_gate(lower, upper, u_upper, kappa, ec=.03, em=.01):
    """Optimize a gate inside a simultaneous reference-confidence event.

    Returned feasibility uses freshly evaluated bounds, not optimizer status.
    A positive upper contrast is an infeasible improvement requirement, even
    when the coverage-constrained optimization itself has a feasible solution.
    """
    m=len(u_upper)
    if not 0<=kappa<=1:
        raise ValueError('Coverage must be in [0,1]')
    if kappa==0:
        # A nontrivial optimum is still sought; zero is a valid fallback.
        pass
    if kappa==1:
        r=np.ones(m)
        value=risk_upper(r,lower,upper,u_upper,ec,em)
        return {'gate':r,'risk_upper':value,'coverage_lower':1.,'certifies':value<0}
    def obj(x):return audit_dual_value_grad(x[:m],lower,upper,u_upper,ec,em,*x[m:])
    def cover(x):return coverage_lower(x[:m],lower,upper,ec)-kappa
    def jac_cover(x):
        return np.r_[coverage_lower_and_subgradient(x[:m],lower,upper,ec)[1],0.,0.]
    choices=[]
    starts=[np.ones(m),np.full(m,kappa),np.where(np.asarray(u_upper)<.5,1.,0.)]
    for r0 in starts:
        sol=minimize(obj,np.r_[r0,-1.5,-1.5],jac=True,method='SLSQP',
            bounds=[(0.,1.)]*m+[(-12.,8.)]*2,
            constraints=[{'type':'ineq','fun':cover,'jac':jac_cover}],
            options={'maxiter':500,'ftol':1e-10})
        r=np.clip(sol.x[:m],0,1)
        k=coverage_lower(r,lower,upper,ec)
        if k<kappa:
            a=min(1.,(kappa-k+2e-8)/max(1-k,1e-12))
            r=(1-a)*r+a
            k=coverage_lower(r,lower,upper,ec)
        if k<kappa:
            continue
        f=risk_upper(r,lower,upper,u_upper,ec,em)
        choices.append((f,r,k))
    # The all-expert gate is always coverage feasible.
    if not choices:
        r=np.ones(m)
        choices=[(risk_upper(r,lower,upper,u_upper,ec,em),r,1.)]
    f,r,k=min(choices,key=lambda row:row[0])
    return {'gate':r,'risk_upper':f,'coverage_lower':k,'certifies':bool(f<0 and k>=kappa)}


def projection_cost(u):
    u = np.asarray(u, float)
    out = np.zeros_like(u)
    good = u < .5
    out[good] = -.5*np.log(4*u[good]*(1-u[good]))
    return out


def threshold_lower(lower, upper, u_upper, ec=.03):
    """Common-gate threshold of the confidence-dominating reference family."""
    d = projection_cost(u_upper)
    if not np.all(np.isfinite(d)):
        raise ValueError('This finite-cost implementation requires u_upper > 0')
    if np.ptp(d) < 1e-14:
        return float(d[0])
    def negative_value(log_eta):
        eta = np.exp(log_eta)
        p = maximize_box_simplex(-d, lower, upper)
        return float(eta*ec + eta*logsumexp(log_mass(p)-d/eta))
    sol = minimize_scalar(negative_value, bounds=(-16,10), method='bounded',
                          options={'xatol':1e-9})
    return max(0., -float(sol.fun)-1e-10)
