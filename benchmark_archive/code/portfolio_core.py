"""Shared-adversary routing among frozen experts under two KL budgets.

All experts are evaluated on one joint loss experiment.  Mixture loss is the
expected loss of randomized expert selection, not the loss of a majority vote.
The entropy dual provides upper bounds even if numerical minimization stops
early.  Feasible joint-mass witnesses give independent lower bounds.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar, linprog
from scipy.special import logsumexp
from core import coverage_value_grad, kl


def logmass(p):
    p = np.asarray(p, float)
    out = np.full_like(p, -np.inf)
    np.log(p, out=out, where=p > 0)
    return out


def validate(p, pc, values):
    p, pc, values = map(lambda x: np.asarray(x, float), (p, pc, values))
    if p.ndim != 1 or pc.ndim != 2 or pc.shape != values.shape or len(p) != len(pc):
        raise ValueError('Incompatible context and conditional-value arrays')
    if np.any(p <= 0) or np.any(pc < 0) or not np.isclose(p.sum(), 1) or not np.allclose(pc.sum(1), 1):
        raise ValueError('Positive context masses and normalized conditional laws required')
    return p, pc, values


def joint_divergences(joint, p, pc):
    joint = np.asarray(joint, float)
    q = joint.sum(1)
    ec = kl(q, p)
    em = 0.0
    for c in range(len(q)):
        if q[c] > 0:
            em += q[c] * kl(joint[c] / q[c], pc[c])
    return float(ec), float(em)


def feasible_witness(joint, p, pc, ec, em):
    """Repair floating-point infeasibility by convex mixing with the reference."""
    joint = np.maximum(np.asarray(joint, float), 0)
    joint /= joint.sum()
    ref = p[:, None] * pc
    dc, dm = joint_divergences(joint, p, pc)
    if dc <= ec + 1e-13 and dm <= em + 1e-13:
        return joint
    lo, hi = 0.0, 1.0
    for _ in range(65):
        a = (lo + hi) / 2
        candidate = (1-a) * ref + a * joint
        dc, dm = joint_divergences(candidate, p, pc)
        if dc <= ec and dm <= em:
            lo = a
        else:
            hi = a
    return (1-lo) * ref + lo * joint


def dual_components(p, pc, values, ec, em, logs):
    """Return dual value, log-temperature gradient and exponential-tilt law."""
    eta, lam = np.exp(logs)
    logits = logmass(pc) + values / lam
    log_m = logsumexp(logits, axis=1)
    cond = np.exp(logits - log_m[:, None])
    mean = np.sum(cond * values, axis=1)
    conditional_kl = mean / lam - log_m
    if ec == 0 or len(p) == 1:
        q = p
        value = lam * em + lam * np.dot(p, log_m)
        gradient = np.array([0., lam * (em - q @ conditional_kl)])
    else:
        logits_q = logmass(p) + lam / eta * log_m
        log_norm = logsumexp(logits_q)
        q = np.exp(logits_q - log_norm)
        context_kl = float(q @ (lam / eta * log_m - log_norm))
        value = eta * ec + lam * em + eta * log_norm
        gradient = np.array([eta * (ec-context_kl), lam * (em-q@conditional_kl)])
    return float(value), gradient, q[:, None] * cond


def robust_risk(p, pc, values, ec=.03, em=.01, starts=3):
    p, pc, values = validate(p, pc, values)
    if ec < 0 or em < 0:
        raise ValueError('KL budgets must be nonnegative')
    if em == 0:
        means = np.sum(pc * values, axis=1)
        if ec == 0 or len(p) == 1 or np.ptp(means) < 1e-13:
            value, q = float(p @ means), p.copy()
        else:
            def fun(t):
                eta = np.exp(t)
                return eta * ec + eta * logsumexp(logmass(p)+means/eta)
            sol = minimize_scalar(fun, bounds=(-18, 15), method='bounded',
                                  options={'xatol':1e-11})
            eta = np.exp(sol.x)
            q = np.exp(logmass(p)+means/eta-logsumexp(logmass(p)+means/eta))
            value = float(sol.fun)
        joint = feasible_witness(q[:, None]*pc, p, pc, ec, em)
        lower = float(np.sum(joint*values))
        return {'upper':value+1e-10, 'lower':lower, 'gap':max(0., value+1e-10-lower),
                'joint':joint, 'logs':None, 'success':True}
    if np.ptp(values[pc>0]) < 1e-13:
        value = float(values[pc>0][0])
        return {'upper':value, 'lower':value, 'gap':0.,
                'joint':p[:,None]*pc, 'logs':None, 'success':True}
    seeds = [(-1.,-1.), (-3.,-3.), (1.,-2.), (-1.,1.)][:starts]
    def fun(t):
        f,g,_ = dual_components(p,pc,values,ec,em,t)
        return f,g
    sols = [minimize(fun, seed, jac=True, method='L-BFGS-B',
                     bounds=[(-18,14)]*2,
                     options={'ftol':1e-14,'gtol':1e-9,'maxiter':350}) for seed in seeds]
    sol = min(sols,key=lambda s:s.fun)
    f,_,joint = dual_components(p,pc,values,ec,em,sol.x)
    joint = feasible_witness(joint,p,pc,ec,em)
    lower = float(np.sum(joint*values))
    upper = min(float(f)+1e-10,float(np.max(values[pc>0])))
    return {'upper':upper,'lower':lower,'gap':max(0.,upper-lower),
            'joint':joint,'logs':sol.x,'success':bool(sol.success)}


def solve_portfolio_gate(p, pc, z, kappa=.5, ec=.03, em=.01, nstart=4):
    """Minimize a shared robust contrast at worst-context coverage >=kappa."""
    p, pc, z = map(lambda x:np.asarray(x,float),(p,pc,z))
    m, j = len(p), z.shape[1]
    if not 0 <= kappa <= 1 or z.shape[0] != pc.shape[1]:
        raise ValueError('Invalid expert support or coverage')
    if em <= 0:
        raise ValueError('Routing optimizer uses a positive mechanism budget')
    def obj(x):
        r=x[:m*j].reshape(m,j)
        value, temp_grad, joint=dual_components(p,pc,r@z.T,ec,em,x[-2:])
        return value,np.r_[(joint@z).ravel(),temp_grad]
    def cover(x):
        a=x[:m*j].reshape(m,j).sum(1)
        return coverage_value_grad(p,a,ec)[0]-kappa
    def cover_jac(x):
        a=x[:m*j].reshape(m,j).sum(1)
        q=coverage_value_grad(p,a,ec)[1]
        return np.r_[np.repeat(q,j),0.,0.]
    rows=np.zeros((m,m*j+2))
    for c in range(m):rows[c,c*j:(c+1)*j]=-1
    constraints=[{'type':'ineq','fun':lambda x:1-x[:m*j].reshape(m,j).sum(1),
                  'jac':lambda x:rows},
                 {'type':'ineq','fun':cover,'jac':cover_jac}]
    means=pc@z
    empirical=np.zeros((m,j)); empirical[np.arange(m),np.argmin(means,axis=1)]=1
    initial=[np.full((m,j),1/j),np.full((m,j),max(kappa,.05)/j),empirical]
    best_single=int(np.argmin(p@means))
    single=np.zeros((m,j));single[:,best_single]=1
    initial.append(single)
    candidates=[]
    if kappa == 0:
        zero = np.zeros((m,j))
        exact = robust_risk(p,pc,zero@z.T,ec,em)
        candidates.append((0.,zero,0.,exact,True))
    for r0 in initial[:nstart]:
        sol=minimize(obj,np.r_[r0.ravel(),-1.5,-1.5],jac=True,method='SLSQP',
            bounds=[(0.,1.)]*(m*j)+[(-14.,10.)]*2,constraints=constraints,
            options={'ftol':2e-10,'maxiter':400})
        r=np.maximum(sol.x[:m*j].reshape(m,j),0)
        r/=np.maximum(1,r.sum(1))[:,None]
        cover_value=coverage_value_grad(p,r.sum(1),ec)[0]
        if cover_value < kappa:
            alpha=min(1.,(kappa-cover_value+2e-9)/max(1-cover_value,1e-12))
            r=(1-alpha)*r+alpha/j
        wc=coverage_value_grad(p,r.sum(1),ec)[0]
        if wc < kappa-1e-8:continue
        risk=robust_risk(p,pc,r@z.T,ec,em)
        candidates.append((risk['upper'],r,wc,risk,bool(sol.success)))
    if not candidates:raise ArithmeticError('No feasible portfolio gate')
    value,r,wc,risk,success=min(candidates,key=lambda x:x[0])
    return {'gate':r,'robust':value,'worst_coverage':float(wc),
            'nominal_coverage':float(p@r.sum(1)),'risk_gap':risk['gap'],
            'risk_joint':risk['joint'],'optimizer_success':success}


def nominal_gate(p, pc, z, kappa=.5, ec=.03):
    """ERM comparator with the same worst-context coverage constraint."""
    p,pc,z=map(lambda x:np.asarray(x,float),(p,pc,z))
    m,j=len(p),z.shape[1]
    cost=(p[:,None]*(pc@z)).ravel()
    def cover(r):return coverage_value_grad(p,r.reshape(m,j).sum(1),ec)[0]-kappa
    def jac(r):return np.repeat(coverage_value_grad(p,r.reshape(m,j).sum(1),ec)[1],j)
    rows=np.zeros((m,m*j))
    for c in range(m):rows[c,c*j:(c+1)*j]=-1
    sol=minimize(lambda r:(cost@r,cost),np.full(m*j,1/j),jac=True,
        method='SLSQP',bounds=[(0.,1.)]*(m*j),constraints=[
          {'type':'ineq','fun':lambda r:1-r.reshape(m,j).sum(1),'jac':lambda r:rows},
          {'type':'ineq','fun':cover,'jac':jac}],options={'ftol':1e-11,'maxiter':300})
    r=np.maximum(sol.x.reshape(m,j),0);r/=np.maximum(1,r.sum(1))[:,None]
    wc=coverage_value_grad(p,r.sum(1),ec)[0]
    if wc<kappa:
        a=min(1.,(kappa-wc+2e-9)/max(1-wc,1e-12));r=(1-a)*r+a/j
    return r


def separate_adversary_gate(p,pc,z,activity,ec=.03,em=.01,nstart=3):
    """Conservative comparator with a different adverse law for every expert.

    The same contextwise total expert activity is imposed on both methods.
    This objective uses sum_j sup_Q E[r_Cj Z_j], not sup_Q E[sum_j r_Cj Z_j].
    """
    p,pc,z,activity=map(lambda x:np.asarray(x,float),(p,pc,z,activity))
    m,j=len(p),z.shape[1]
    def obj(x):
        r=x[:m*j].reshape(m,j);logs=x[m*j:].reshape(j,2)
        value=0.;grad_r=np.zeros((m,j));grad_t=np.zeros((j,2))
        for expert in range(j):
            values=r[:,expert,None]*z[None,:,expert]
            f,g,joint=dual_components(p,pc,values,ec,em,logs[expert])
            value+=f;grad_t[expert]=g;grad_r[:,expert]=joint@z[:,expert]
        return float(value),np.r_[grad_r.ravel(),grad_t.ravel()]
    rows=np.zeros((m,m*j+2*j))
    for c in range(m):rows[c,c*j:(c+1)*j]=1
    empirical=np.zeros((m,j));empirical[np.arange(m),np.argmin(pc@z,axis=1)]=activity
    initial=[np.repeat((activity/j)[:,None],j,axis=1),empirical]
    for expert in np.argsort(p@(pc@z))[:1]:
        single=np.zeros((m,j));single[:,expert]=activity;initial.append(single)
    candidates=[]
    for r0 in initial[:nstart]:
        sol=minimize(obj,np.r_[r0.ravel(),np.full(2*j,-1.5)],jac=True,
          method='SLSQP',bounds=[(0.,1.)]*(m*j)+[(-14.,10.)]*(2*j),
          constraints=[{'type':'eq','fun':lambda x:x[:m*j].reshape(m,j).sum(1)-activity,
                        'jac':lambda x:rows}],options={'ftol':1e-9,'maxiter':400})
        r=np.maximum(sol.x[:m*j].reshape(m,j),0)
        for c in range(m):
            if activity[c]==0:r[c]=0
            elif r[c].sum()>0:r[c]*=activity[c]/r[c].sum()
            else:r[c]=activity[c]/j
        value=sum(robust_risk(p,pc,r[:,e,None]*z[None,:,e],ec,em)['upper'] for e in range(j))
        candidates.append((value,r))
    return min(candidates,key=lambda x:x[0])[1]


def optimum_bracket(p, pc, z, feasible_gate, kappa=.5, ec=.03, em=.01,
                    tolerance=1e-5,max_steps=100):
    """Exchange LP: finite admissible witnesses lower-bound the global optimum."""
    p,pc,z=map(lambda x:np.asarray(x,float),(p,pc,z))
    m,j=len(p),z.shape[1]
    best=np.asarray(feasible_gate,float).copy()
    best_upper=robust_risk(p,pc,best@z.T,ec,em)['upper']
    cost_cuts=[(p[:,None]*pc)@z]
    coverage_cuts=[p]
    lower=-1.
    for iteration in range(max_steps):
        constraints=[];rhs=[]
        for c in range(m):
            row=np.zeros(m*j+1);row[c*j:(c+1)*j]=1
            constraints.append(row);rhs.append(1.)
        for cut in cost_cuts:
            constraints.append(np.r_[cut.ravel(),-1.]);rhs.append(0.)
        for q in coverage_cuts:
            constraints.append(np.r_[-np.repeat(q,j),0.]);rhs.append(-kappa)
        obj=np.r_[np.zeros(m*j),1.]
        sol=linprog(obj,A_ub=np.asarray(constraints),b_ub=np.asarray(rhs),
                    bounds=[(0.,1.)]*(m*j)+[(-1.,1.)],method='highs')
        if not sol.success:raise ArithmeticError(sol.message)
        lower=float(sol.fun)
        r=sol.x[:m*j].reshape(m,j)
        wc,q=coverage_value_grad(p,r.sum(1),ec)
        if kl(q,p)>ec:
            lo,hi=0.,1.
            for _ in range(60):
                a=(lo+hi)/2
                if kl((1-a)*p+a*q,p)<=ec:lo=a
                else:hi=a
            q=(1-lo)*p+lo*q
        coverage_cuts.append(q)
        risk=robust_risk(p,pc,r@z.T,ec,em)
        cost_cuts.append(risk['joint']@z)
        if wc>=kappa-1e-10 and risk['upper']<best_upper:
            best_upper=risk['upper'];best=r.copy()
        if best_upper-lower<=tolerance:break
    return {'lower':lower,'upper':float(best_upper),'gap':float(best_upper-lower),
            'iterations':iteration+1,'gate':best,'converged':best_upper-lower<=tolerance}
