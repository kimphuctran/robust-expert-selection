#!/usr/bin/env python3
"""Exact finite-support sensitivity calculations for robust expert selection."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.optimize import brentq, minimize, Bounds, LinearConstraint
from scipy.special import rel_entr, logsumexp

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'


def worst_loss(p,loss,radius):
    p=np.asarray(p,dtype=float);loss=np.asarray(loss,dtype=float)
    maximum=float(np.max(loss))
    pmax=float(p[loss>=maximum-1e-14].sum())
    if radius >= -np.log(pmax):
        q=np.where(loss>=maximum-1e-14,p/pmax,0)
        return maximum,float('inf'),q,float(-np.log(pmax))
    def law(beta):
        logq=np.log(p)+beta*loss
        return np.exp(logq-logsumexp(logq))
    def divergence(beta):
        q=law(beta)
        return float(rel_entr(q,p).sum())
    upper=1.
    while divergence(upper)<radius:
        upper*=2
    beta=brentq(lambda b: divergence(b)-radius,0,upper,xtol=1e-12)
    q=law(beta)
    return float(q@loss),float(beta),q,divergence(beta)


def crossing_curve():
    p=np.array([.6,.3,.1])
    rows=[]
    for weight in np.linspace(0,1,401):
        losses=np.array([0,.7*(1-weight),weight+.7*(1-weight)])
        val,beta,q,d=worst_loss(p,losses,.8)
        dual=(.8+logsumexp(np.log(p)+beta*losses))/beta
        rows.append({'weight_expert_1':float(weight),'robust_loss':val,
                     'relative_cost':val-.6,'dual_value':float(dual),
                     'inverse_temperature':beta,'target_kl':d,
                     'q00':q[0],'q01':q[1],'q11':q[2]})
    upper=.2+.25*np.log(.6+.3*np.exp(1.4)+.1*np.exp(3.4))
    assert max(abs(r['target_kl']-.8) for r in rows)<1e-10
    assert max(abs(r['dual_value']-r['robust_loss']) for r in rows)<1e-10
    return rows,upper


def threshold(e,delta):
    return float(-np.log(delta+np.sqrt((2*e-delta)*(2-2*e-delta))))


def uncertain_projection(e_low,e_high,delta):
    e=(e_low+e_high)/2
    a=.7*(e-delta/2)
    p=np.array([1-2*e+a,e-a,e-a,a])
    start=np.r_[p,np.full(4,.25)]
    eq=np.array([[1,1,1,1,0,0,0,0],
                 [0,0,0,0,1,1,1,1]],dtype=float)
    rhs=np.array([1,1])
    ieq=np.array([[0,1,1,0,0,0,0,0],
                  [0,0,1,1,0,0,0,0],
                  [0,1,0,1,0,0,0,0],
                  [0,0,0,0,0,0,1,1],
                  [0,0,0,0,0,1,0,1]],dtype=float)
    lo=np.array([delta,e_low,e_low,.5,.5])
    hi=np.array([np.inf,e_high,e_high,np.inf,np.inf])
    equal_rows=np.isfinite(hi)&(lo==hi)
    constraints=[LinearConstraint(eq,rhs,rhs)]
    if np.any(equal_rows):
        constraints.append(LinearConstraint(ieq[equal_rows],lo[equal_rows],hi[equal_rows]))
    constraints.append(LinearConstraint(ieq[~equal_rows],lo[~equal_rows],hi[~equal_rows]))
    result=minimize(lambda x:float(rel_entr(x[4:],x[:4]).sum()),start,
                    jac=lambda x:np.r_[-x[4:]/x[:4],np.log(x[4:]/x[:4])+1],
                    method='SLSQP',bounds=Bounds(np.full(8,1e-12),np.ones(8)),
                    constraints=constraints,
                    options={'ftol':1e-12,'maxiter':2000})
    residual=max(float(np.max(np.abs(eq@result.x-rhs))),
                 float(np.max(np.maximum(0,lo-ieq@result.x))),
                 float(np.max(np.maximum(0,ieq@result.x-hi))))
    value=threshold(e_high,delta)
    return {'error_lower':e_low,'error_upper':e_high,'disagreement_lower':delta,
            'reference_constraint':'both marginal errors lie in the same interval; equality is not imposed',
            'closed_form':value,'joint_primal':float(result.fun),
            'gap':abs(value-result.fun),'constraint_residual':residual,
            'success':bool(result.success),'reference':result.x[:4].tolist(),
            'neutraliser':result.x[4:].tolist()}


def main():
    OUT.mkdir(exist_ok=True)
    curve,bound=crossing_curve()
    with (OUT/'crossing_marginal_curve.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=curve[0]);w.writeheader();w.writerows(curve)
    projections=[uncertain_projection(.4-w,.4+w,d)
                 for w in [0,.005,.01,.02] for d in [.4,.6,.75]]
    assert all(r['success'] and r['gap']<2e-8 and r['constraint_residual']<1e-8 for r in projections)
    rho=np.exp(-.05)
    marginal_sensitivity=[{'error_half_width':w,'largest_marginal_error':.4+w,
                           'threshold_at_disagreement_0_6':threshold(.4+w,.6),
                           'critical_disagreement':(4*(.4+w)*(.6-w)-rho*rho)/(2*(1-rho))}
                          for w in [0,.005,.01,.02]]
    report={'crossing_reference_nonzero_masses':[.6,.3,.1],
            'crossing_radius':.8,'fallback_loss':.6,
            'expert1_robust_loss':curve[-1]['robust_loss'],
            'expert2_robust_loss':curve[0]['robust_loss'],
            'half_mixture_robust_loss':curve[200]['robust_loss'],
            'half_mixture_analytic_upper_bound':float(bound),
            'best_grid_weight':min(curve,key=lambda r:r['robust_loss'])['weight_expert_1'],
            'best_grid_loss':min(r['robust_loss'] for r in curve),
            'maximum_kl_residual':max(abs(r['target_kl']-.8) for r in curve),
            'maximum_primal_dual_residual':max(abs(r['dual_value']-r['robust_loss']) for r in curve),
            'uncertain_marginal_projection_cases':projections,
            'marginal_sensitivity':marginal_sensitivity}
    (OUT/'model_sensitivity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='uncertain_marginal_projection_cases'},indent=2))

if __name__=='__main__':
    main()
