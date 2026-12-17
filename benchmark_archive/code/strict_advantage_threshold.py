"""Exact plug-in boundary for existence of a robust contextual advantage.

This is an analysis of a specified finite reference law, not a population
confidence certificate. Numerical checks supplement the proof in notes/.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]


def relative_entropy(q,p):
    q=np.asarray(q,float);p=np.asarray(p,float)
    mask=q>0
    if np.any(p[mask]<=0):return float('inf')
    return float(np.sum(q[mask]*np.log(q[mask]/p[mask])))


def conditional_neutralization(pc,z):
    """Return minimal KL costs and attaining nonnegative-mean conditionals."""
    pc=np.asarray(pc,float);z=np.asarray(z,float)
    if pc.ndim!=2 or pc.shape[1]!=len(z) or np.any(pc<0) or not np.allclose(pc.sum(axis=1),1):
        raise ValueError('conditional reference probabilities must form rows of a simplex')
    costs=[];neutral=[]
    for row in pc:
        if row@z>=0:
            costs.append(0.);neutral.append(row.copy());continue
        allowed=row>0
        maximum=np.max(z[allowed])
        if maximum<0:
            costs.append(float('inf'));neutral.append(np.full(len(z),np.nan));continue
        if maximum==0:
            q=np.where(z==0,row,0.);q/=q.sum()
            costs.append(relative_entropy(q,row));neutral.append(q);continue
        zz=z[allowed];logp=np.log(row[allowed])
        def tilted(t):
            a=logp+t*zz;return np.exp(a-logsumexp(a))
        upper=1.
        while tilted(upper)@zz<0:upper*=2
        t=brentq(lambda t:tilted(t)@zz,0.,upper,xtol=1e-14)
        q=np.zeros_like(row);q[allowed]=tilted(t)
        costs.append(max(0.,relative_entropy(q,row)));neutral.append(q)
    return np.array(costs),np.asarray(neutral)


def context_threshold(p,d,epsilon):
    """Min q·d over KL(q||p)<=epsilon, with exact boundary-mass cases."""
    p=np.asarray(p,float);d=np.asarray(d,float)
    if p.ndim!=1 or d.shape!=p.shape or np.any(p<=0) or not np.isclose(p.sum(),1) or epsilon<0:
        raise ValueError('positive context reference and nonnegative radius required')
    if not np.all(np.isfinite(d)):
        raise ValueError('this theorem and implementation assume all d_c finite')
    if epsilon==0:return float(p@d),p.copy()
    low=float(d.min());minimizers=d==low;mass=float(p[minimizers].sum())
    if epsilon>=-np.log(mass):
        q=np.where(minimizers,p/mass,0.)
        return low,q
    spread=float(d.max()-low)
    scaled=(d-low)/spread
    def tilted(logt):
        a=np.log(p)-scaled/np.exp(logt)
        return np.exp(a-logsumexp(a))
    logt=brentq(lambda t:relative_entropy(tilted(t),p)-epsilon,-40.,40.,xtol=1e-13)
    q=tilted(logt)
    return float(q@d),q


def negative_part_primal(p,pc,z,ec,em):
    """Independent joint-law convex solve of min sum q[-E Z]_+.

    This implements the minimax identity directly, without the Gibbs dual in
    core.py or the threshold formula. Used for focused numerical checks.
    """
    p=np.asarray(p,float);pc=np.asarray(pc,float);z=np.asarray(z,float)
    m=len(p);ci,zi=np.nonzero(pc>0);probs=pc[ci,zi];zz=z[zi];n=len(ci)
    def stats(x):
        joint=x[:n];q=np.bincount(ci,weights=joint,minlength=m)
        a=np.bincount(ci,weights=joint*zz,minlength=m)
        return joint,q,a
    def constraints(x):
        joint,q,a=stats(x)
        dc=relative_entropy(q,p)
        dm=relative_entropy(joint,q[ci]*probs)
        return np.r_[ec-dc,em-dm,x[n:]+a]
    def jacobian(x):
        joint,q,a=stats(x)
        cq=np.maximum(q,1e-300);cj=np.maximum(joint,1e-300)
        out=np.zeros((2+m,n+m))
        out[0,:n]=-(np.log(cq[ci]/p[ci])+1)
        out[1,:n]=-np.log(cj/(cq[ci]*probs))
        for c in range(m):out[2+c,:n]=np.where(ci==c,zz,0.)
        out[2:,n:]=np.eye(m)
        return out
    joint=p[ci]*probs
    a=np.bincount(ci,weights=joint*zz,minlength=m)
    x0=np.r_[joint,np.maximum(-a,0.)]
    objective=np.r_[np.zeros(n),np.ones(m)]
    restrictions=[{'type':'eq','fun':lambda x:x[:n].sum()-1.,
                   'jac':lambda x:np.r_[np.ones(n),np.zeros(m)]},
                  {'type':'ineq','fun':constraints,'jac':jacobian}]
    def solve(start,tolerance):
        return minimize(lambda x:float(objective@x),start,jac=lambda x:objective,
            method='SLSQP',bounds=[(0.,1.)]*n+[(0.,float(np.max(np.abs(z))))]*m,
            constraints=restrictions,options={'ftol':tolerance,'maxiter':2000})
    sol=solve(x0,1e-11)
    if not sol.success:
        # Structural support can put several constraints exactly at their
        # boundary. The restart tolerance is below the phase check tolerance.
        sol=solve(sol.x,2e-9)
    residual=float(min(np.min(constraints(sol.x)),-abs(sol.x[:n].sum()-1)))
    if residual < -2e-7:
        raise RuntimeError(f'Joint-law solve infeasible: residual={residual}; {sol.message}')
    return {'negative_part':float(sol.fun),'minimum_gate_risk':-float(sol.fun),
            'success':bool(sol.success),'constraint_residual':residual}


def reference_rows():
    out=ROOT/'results'
    for seed in [17,29,43]:
        path=out/f'civilcomments_gate_lock_seed{seed}.json'
        obj=json.loads(path.read_text())
        yield 'CivilComments-WILDS',f'seed{seed}',np.array(obj['reference_p']),np.array(obj['reference_pc']),np.array([-1.,1.]),path
    path=out/'gas_frozen_designs.json'
    obj=json.loads(path.read_text())
    for design in obj['designs']:
        yield 'Gas Sensor Drift',design['pair'],np.array(design['p']),np.array(design['pc']),np.array([-1.,0.,1.]),path


def run():
    out=ROOT/'results';rows=[];witnesses=[];phases=[]
    for dataset,pair,p,pc,z,path in reference_rows():
        costs,neutral=conditional_neutralization(pc,z)
        psi,q=context_threshold(p,costs,.03)
        moments=q*(neutral@z)
        mechanism=sum(q[c]*relative_entropy(neutral[c],pc[c]) for c in range(len(p)))
        witness={'dataset':dataset,'pair':pair,'p':p.tolist(),'d':costs.tolist(),
                 'q':q.tolist(),'conditional_neutralizer':neutral.tolist(),
                 'context_KL':relative_entropy(q,p),'mechanism_KL':mechanism,
                 'contextual_contrasts':moments.tolist(),'source_file':path.name}
        witnesses.append(witness)
        rows.append({'dataset':dataset,'pair':pair,'contexts':len(p),'epsilon_context':.03,
                     'epsilon_mechanism':.01,'psi':psi,
                     'strict_advantage_exists':bool(.01<psi),
                     'neutralizer_context_KL':witness['context_KL'],
                     'neutralizer_mechanism_KL':mechanism,
                     'minimum_neutralized_contextual_contrast':float(moments.min()),
                     'costs':json.dumps(costs.tolist())})
        if dataset=='CivilComments-WILDS':
            for radius in np.linspace(0,.1,101):
                value,_=context_threshold(p,costs,float(radius))
                phases.append({'dataset':dataset,'pair':pair,'epsilon_context':radius,'psi':value})
    pd.DataFrame(rows).to_csv(out/'strict_threshold.csv',index=False)
    pd.DataFrame(phases).to_csv(out/'strict_threshold_phase.csv',index=False)
    checks=[]
    # Three small finite models exercise both sides and the exact equality.
    cases=[(np.array([.35,.65]),np.array([[.8,.2],[.6,.4]]),np.array([-1.,1.])),
           (np.array([.2,.35,.45]),np.array([[.2,.8],[.75,.25],[.6,.4]]),np.array([-1.,1.])),
           (np.array([.25,.75]),np.array([[0.,1.,0.],[.7,.2,.1]]),np.array([-1.,0.,1.]))]
    for i,(p,pc,z) in enumerate(cases):
        d,neutral=conditional_neutralization(pc,z);psi,q=context_threshold(p,d,.02)
        for factor in [.8,1.,1.2]:
            fit=negative_part_primal(p,pc,z,.02,factor*psi)
            checks.append({'case':i,'factor':factor,'psi':psi,'epsilon_mechanism':factor*psi,**fit})
            if factor<1 and fit['negative_part']<=1e-6:
                raise AssertionError('Below-threshold strict advantage not resolved by primal check')
            if factor>=1 and fit['negative_part']>2e-6:
                raise AssertionError('At/above-threshold common adversary not resolved by primal check')
    pd.DataFrame(checks).to_csv(out/'strict_threshold_numerical_checks.csv',index=False)
    manifest={'interpretation':'Exact characterization of the specified plug-in reference laws; not a population statistical certificate',
              'primary_minimax_source':{'author':'Maurice Sion','year':1958,'theorem':'3.4, page 174',
                 'doi':'10.2140/pjm.1958.8.171','url':'https://msp.org/pjm/1958/8-1/pjm-v8-n1-p14-s.pdf'},
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'reference_file_sha256':{w['source_file']:hashlib.sha256((out/w['source_file']).read_bytes()).hexdigest() for w in witnesses},
              'witnesses':witnesses,'focused_primal_checks':checks}
    (out/'strict_threshold_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.8,3.7),layout='constrained')
    phase=pd.DataFrame(phases)
    for pair,part in phase.groupby('pair'):
        ax.plot(part.epsilon_context,part.psi,label=f'CivilComments {pair}',lw=1.6)
    ax.axhline(.01,color='#b64f36',ls='--',label='Specified mechanism radius 0.01')
    ax.axvline(.03,color='#777777',lw=.8,ls=':')
    ax.set_yscale('log');ax.set_xlabel('Allowed context KL');ax.set_ylabel(r'Mechanism KL threshold, $\psi(\epsilon_C)$')
    ax.set_ylim(.0004,.02);ax.legend(fontsize=8,loc='upper right')
    fig.savefig(out/'strict_threshold_phase.pdf',bbox_inches='tight')
    fig.savefig(out/'strict_threshold_phase.png',dpi=180,bbox_inches='tight')
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))


if __name__=='__main__':run()
