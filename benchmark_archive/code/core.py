"""Finite-support task-relative gated transfer under two KL shift budgets.
Numerical algorithms for finite-support paired-cost transfer.
"""
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize


def _log_mass(p):
    """Log masses without warnings; zero entries retain exact structural support."""
    p=np.asarray(p,float)
    out=np.full_like(p,-np.inf)
    np.log(p,out=out,where=p>0)
    return out


def kl(q,p):
    q=np.asarray(q,float);p=np.asarray(p,float)
    mask=q>0
    return float(np.dot(q[mask],_log_mass(q[mask])-_log_mass(p[mask])))


def dual_objective(p, pc, z, r, ec, em, eta, lam):
    p=np.asarray(p,float);pc=np.asarray(pc,float);z=np.asarray(z,float);r=np.asarray(r,float)
    logmc=logsumexp(_log_mass(pc)+r[:,None]*z[None,:]/lam,axis=1)
    return float(eta*ec+lam*em+eta*logsumexp(_log_mass(p)+lam/eta*logmc))


def robust_gap(p, pc, z, r, ec=.03,em=.01, return_duals=False):
    r=np.asarray(r,float)
    if not np.any(np.abs(r)>1.e-12):
        return (0.,(0.,0.)) if return_duals else 0.
    if not np.any((np.asarray(pc)>0) &
                  (r[:,None]*np.asarray(z)[None,:]!=0)):
        # Frozen policies that agree have identically zero paired loss;
        # KL tilting cannot create outcomes outside their structural support.
        return (0.,(0.,0.)) if return_duals else 0.
    def f(x):
        return dual_objective(p,pc,z,r,ec,em,np.exp(x[0]),np.exp(x[1]))
    starts=[(-1.0,-1.0),(-2.5,-2.5),(-1.,-3.),(0.,0.),(-4.,-4.),(1.,-1.),(-1.,1.)]
    res=[minimize(f,s,method='L-BFGS-B',bounds=[(-13,5),(-13,5)],options={'maxiter':200,'ftol':1e-12}) for s in starts]
    best=min(res,key=lambda x:x.fun)
    if return_duals: return float(best.fun),tuple(np.exp(best.x))
    return float(best.fun)


def certificate(p,z,obs_by_context,r,ec=.03,em=.01,delta=.05,
                lambdas=None,etas=None,mc_num=1):
    """Finite-grid one-sided simultaneous certificate for candidate gate.
    Union multiplicity mc_num is number of candidate gates simultaneously evaluated.
    Each obs_by_context must be independent of model fitting and any non-predeclared gates.
    """
    if lambdas is None:lambdas=np.array([.15,.25,.4,.7,1.,1.8,3.,5.])
    if etas is None:etas=np.array([.15,.25,.4,.7,1.,1.8,3.,5.])
    m=len(p); r=np.asarray(r,float)
    if np.max(abs(r))<1e-12:return 0.
    best=float('inf')
    for lam in lambdas:
        upper=[]
        for c in range(m):
            a=np.asarray(obs_by_context[c],float)
            if len(a)==0:return float('inf')
            t=np.exp(r[c]*a/lam)
            hi=np.exp(abs(r[c])/lam);lo=np.exp(-abs(r[c])/lam)
            bound=(hi-lo)*np.sqrt(np.log(m*len(lambdas)*mc_num/delta)/(2*len(a)))
            upper.append(min(hi,float(np.mean(t)+bound)))
        upper=np.array(upper)
        for eta in etas:
            value=eta*ec+lam*em+eta*logsumexp(np.log(p)+lam/eta*np.log(upper))
            best=min(best,value)
    return best


def make_model(which='driving'):
    if which=='factory':
        p=np.array([.55,.25,.15,.05]);plus=np.array([.25,.38,.60,.90]);
    elif which=='driving':
        p=np.array([.65,.20,.10,.05]);plus=np.array([.30,.55,.70,.95]);
    elif which=='stable':
        p=np.array([.50,.30,.15,.05]);plus=np.array([.05,.10,.18,.28]);
    else:raise ValueError(which)
    pc=np.column_stack([1-plus,plus]);z=np.array([-1.,1.])
    return p,pc,z


from scipy.optimize import minimize_scalar

def dual_value_grad(p,pc,z,r,ec,em,eta,lam):
    p=np.asarray(p,float);pc=np.asarray(pc,float);z=np.asarray(z,float);r=np.asarray(r,float)
    x=_log_mass(pc)+r[:,None]*z[None,:]/lam
    logmc=logsumexp(x,axis=1)
    qc=np.exp(x-logmc[:,None])
    mq=np.sum(qc*z[None,:],axis=1)
    a=_log_mass(p)+lam/eta*logmc
    logz=logsumexp(a)
    q=np.exp(a-logz)
    f=float(eta*ec+lam*em+eta*logz)
    # For an exponential tilt, log(Q/P)=r*z/lam-logmc on its support.
    # This identity avoids both 0*log(0) after underflow and inf-inf at
    # structural zeros, without adding probability to impossible outcomes.
    cond_kl=(r/lam)*mq-logmc
    g_r=q*mq
    g_eta=float(eta*(ec-kl(q,p)))
    g_lam=float(lam*(em-q@cond_kl))
    return f,np.r_[g_r,g_eta,g_lam]


def coverage_value_grad(p,r,ec):
    p=np.asarray(p,float);r=np.asarray(r,float)
    if np.ptp(r)<1e-13:return float(r[0]),p.copy()
    def obj(logeta):
        eta=np.exp(logeta)
        return eta*ec+eta*logsumexp(_log_mass(p)-r/eta)
    res=minimize_scalar(obj,method='bounded',bounds=(-13,7),options={'xatol':2e-7})
    eta=np.exp(res.x)
    q=np.exp(_log_mass(p)-r/eta-logsumexp(_log_mass(p)-r/eta))
    return -float(res.fun),q

# Override the original coverage helper with its exact 1D dual evaluation.
def worst_coverage(p,r,ec):
    return coverage_value_grad(p,r,ec)[0]


def solve_gate_worst_coverage(p,pc,z,kappa,ec=.03,em=.01,nstart=5,seed=12):
    p=np.asarray(p,float);m=len(p);rng=np.random.default_rng(seed)
    if kappa>=1-1e-12:
        r=np.ones(m)
        return {'robust':robust_gap(p,pc,z,r,ec,em),'gate':r,'nominal_coverage':1.,'worst_coverage':1.,'success':True}
    def obj(x):
        return dual_value_grad(p,pc,z,x[:m],ec,em,np.exp(x[m]),np.exp(x[m+1]))
    def jac(x):return obj(x)[1]
    def cover(x):return coverage_value_grad(p,x[:m],ec)[0]-kappa
    def cover_jac(x):return np.r_[coverage_value_grad(p,x[:m],ec)[1],0.,0.]
    cons=[{'type':'ineq','fun':cover,'jac':cover_jac}]
    bounds=[(0,1)]*m+[(-10,5),(-10,5)]
    candidates=[]
    for i in range(nstart):
        if i==0:r0=np.ones(m)
        elif i==1:r0=np.full(m,kappa)
        elif i==2:r0=np.r_[np.ones(min(2,m)),np.zeros(max(0,m-2))]
        else:r0=rng.uniform(.3,1,m)
        r0=np.minimum(1,r0+max(0,kappa-worst_coverage(p,r0,ec)) * 6)
        res=minimize(lambda x:obj(x)[0],np.r_[r0,-1.5,-1.5],jac=jac,method='SLSQP',bounds=bounds,constraints=cons,options={'maxiter':250,'ftol':1e-9})
        if np.isfinite(res.fun):
            gate=np.clip(res.x[:m],0,1)
            wc=worst_coverage(p,gate,ec)
            if wc>=kappa-3e-4:
                if wc<kappa:
                    # K((1-alpha)*r+alpha*1)=(1-alpha)*K(r)+alpha.
                    # Repair the optimizer's feasibility tolerance before
                    # reporting or comparing a gate's robust objective.
                    alpha=min(1.,(kappa-wc+2e-8)/max(1.-wc,1e-12))
                    gate=(1.-alpha)*gate+alpha
                    wc=worst_coverage(p,gate,ec)
                if wc<kappa-1e-7:
                    continue
                actual=robust_gap(p,pc,z,gate,ec,em)
                candidates.append((actual,gate,wc,res.success))
    if not candidates: raise RuntimeError('No feasible solution')
    actual,gate,wc,success=min(candidates,key=lambda s:s[0])
    return {'robust':actual,'gate':gate,'nominal_coverage':float(p@gate),
            'worst_coverage':wc,'success':success}

def solve_gate(p,pc,z,kappa,ec=.03,em=.01,nstart=6,seed=234):
    p=np.asarray(p,float);m=len(p);rng=np.random.default_rng(seed)
    if kappa>=1-1e-12:
        r=np.ones(m)
        return {'robust':robust_gap(p,pc,z,r,ec,em),'gate':r,
                'coverage':1.0,'dual_optim':0.,'success':True,'restarts':1}
    def obj(x):return dual_value_grad(p,pc,z,x[:m],ec,em,np.exp(x[m]),np.exp(x[m+1]))
    cons=[{'type':'ineq','fun':lambda x:float(p@x[:m]-kappa),
           'jac':lambda x:np.r_[p,0.,0.]}]
    bounds=[(0,1)]*m+[(-10,5),(-10,5)]
    candidates=[]
    for i in range(nstart):
        if i==0:r0=np.ones(m)
        elif i==1:r0=np.full(m,kappa)
        elif i==2:r0=np.r_[1.,np.zeros(m-1)]
        else:r0=rng.uniform(.3,1,m)
        if p@r0<kappa:r0=np.clip(r0+(1-r0)*(kappa-p@r0)/max(1-p@r0,1e-12),0,1)
        res=minimize(lambda x:obj(x)[0],np.r_[r0,-1.5,-1.5],jac=lambda x:obj(x)[1],
             method='SLSQP',bounds=bounds,constraints=cons,options={'maxiter':250,'ftol':1e-9})
        if np.isfinite(res.fun) and p@res.x[:m]>=kappa-2e-4:
            gate=np.clip(res.x[:m],0,1)
            candidates.append((robust_gap(p,pc,z,gate,ec,em),gate,res))
    if not candidates:raise RuntimeError('No feasible gate')
    val,gate,sol=min(candidates,key=lambda x:x[0])
    return {'robust':val,'gate':gate,'coverage':float(p@gate),
            'dual_optim':float(sol.fun),'success':sol.success,'restarts':len(candidates)}
