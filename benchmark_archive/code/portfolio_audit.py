"""CDF confidence bands for a finite family of frozen routing policies.

DKW-Massart controls each conditional scalar paired-loss distribution.  Moving
the confidence-band width from the empirical lower tail to the known upper
endpoint yields a stochastic upper reference for every positive exponential
moment.  This event is uniform in dual temperatures, not in arbitrary new gates.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import beta
from portfolio_core import logmass
from interval_certificate import maximize_box_simplex, coverage_lower


def marginal_intervals(counts,delta):
    counts=np.asarray(counts,int);m=len(counts);n=int(counts.sum())
    if n==0:return np.zeros(m),np.ones(m)
    tail=delta/(2*m)
    lower=np.array([0. if k==0 else beta.ppf(tail,k,n-k+1) for k in counts])
    upper=np.array([1. if k==n else beta.ppf(1-tail,k+1,n-k) for k in counts])
    return lower,upper


def upper_cdf_reference(observations,upper,delta):
    x=np.asarray(observations,float)
    if not 0<delta<1:raise ValueError('Invalid confidence allocation')
    if len(x)==0:return np.array([upper]),np.array([1.]),1.
    if np.any(x>upper+1e-9):raise ValueError('Observed loss exceeds declared endpoint')
    eps=min(1.,np.sqrt(np.log(2/delta)/(2*len(x))))
    vals,counts=np.unique(np.minimum(x,upper),return_counts=True)
    masses=counts/len(x)
    remaining=eps
    for i in range(len(masses)):
        taken=min(masses[i],remaining);masses[i]-=taken;remaining-=taken
        if remaining<=1e-15:break
    if vals[-1]==upper:
        masses[-1]+=eps
    else:
        vals=np.r_[vals,upper];masses=np.r_[masses,eps]
    keep=masses>1e-15
    vals,masses=vals[keep],masses[keep];masses/=masses.sum()
    return vals,masses,float(eps)


def audited_risk(references, lower,upper,ec=.03,em=.01):
    """Upper robust risk across all reference laws allowed by the CDF event."""
    lower,upper=map(lambda x:np.asarray(x,float),(lower,upper))
    if all(np.all(v==0) for v,w in references):return 0.,{'success':True}
    def objective(t):
        eta,lam=np.exp(t)
        logs=[];means=[]
        for vals,masses in references:
            a=logmass(masses)+vals/lam
            l=logsumexp(a);logs.append(l);means.append(np.exp(a-l)@vals)
        logs=np.array(logs);means=np.array(means)
        p=maximize_box_simplex(logs,lower,upper)
        if ec==0 or len(p)==1:
            q=p
            f=lam*em+lam*p@logs
            g=np.array([0.,lam*(em-q@(means/lam-logs))])
        else:
            logits=logmass(p)+lam/eta*logs
            lognorm=logsumexp(logits);q=np.exp(logits-lognorm)
            dc=q@(lam/eta*logs-lognorm)
            dm=q@(means/lam-logs)
            f=eta*ec+lam*em+eta*lognorm
            g=np.array([eta*(ec-dc),lam*(em-dm)])
        return float(f),g
    sols=[minimize(objective,t,jac=True,method='L-BFGS-B',bounds=[(-17,13)]*2,
                   options={'ftol':1e-13,'gtol':1e-9,'maxiter':400})
          for t in [(-1.,-1.),(-3.,-3.),(1.,-1.)]]
    sol=min(sols,key=lambda s:s.fun)
    absolute_upper=max(float(np.max(v)) for v,w in references)
    return min(float(sol.fun)+1e-10,absolute_upper),{
        'eta':float(np.exp(sol.x[0])),'lambda':float(np.exp(sol.x[1])),
        'success':bool(sol.success)}


def screen_policy(contexts, paired_losses, activity, m=3, ec=.03,em=.01,
                  kappa=.5,delta=.05,number_policies=1):
    """One stage; delta is shared between marginal and finite-policy CDF events."""
    c=np.asarray(contexts,int);g=np.asarray(paired_losses,float)
    activity=np.asarray(activity,float)
    if len(c)!=len(g) or len(activity)!=m:raise ValueError('Unaligned audit arrays')
    counts=np.bincount(c,minlength=m)
    lower,upper=marginal_intervals(counts,delta/2)
    references=[];widths=[]
    for cell in range(m):
        if activity[cell]==0:
            references.append((np.array([0.]),np.array([1.])));widths.append(0.)
        else:
            v,w,e=upper_cdf_reference(g[c==cell],activity[cell],
                delta/(2*m*number_policies))
            references.append((v,w));widths.append(e)
    risk,details=audited_risk(references,lower,upper,ec,em)
    cover=coverage_lower(activity,lower,upper,ec)
    return {'risk_upper':risk,'coverage_lower':cover,
        'accepts':bool(risk<0 and cover>=kappa),'audit_mean':float(g.mean()) if len(g) else None,
        'conditional_counts':counts.tolist(),'cdf_widths':widths,
        'marginal_lower':lower.tolist(),'marginal_upper':upper.tolist(),
        'number_frozen_policies':int(number_policies),'delta_stage':delta,**details}
