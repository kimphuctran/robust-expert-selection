"""Chronological UCI Gas Sensor Array Drift evaluation for frozen TRIT gates.

Main split: train batches 1--3, design gates 4--6, audit 7, target 8--10.
The audit is a nominal-source diagnostic, never a future-time certificate.
Expected randomized losses are evaluated exactly; no coin-flip Monte Carlo.
Run: python code/gas_benchmark.py --data-dir data/benchmarks/gas_sensor_drift_uci224/Dataset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import linprog, minimize
from scipy.stats import beta
from sklearn.datasets import load_svmlight_file
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core import dual_value_grad, kl, robust_gap, solve_gate_worst_coverage, worst_coverage

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results"
Z_SUPPORT = np.array([-1., 0., 1.])
CONFIG = {
    "dataset": "UCI Gas Sensor Array Drift, dataset 224, original 10 batches",
    "training_batches": [1, 2, 3], "specialist_training_batches": [1],
    "gate_design_batches": [4, 5, 6], "nominal_audit_batches": [7],
    "target_batches": [8, 9, 10],
    "model": {"type": "StandardScaler+RBF-SVC", "C": 10., "gamma": "scale",
              "class_weight": "balanced", "decision_function_shape": "ovr"},
    "context": "0=prediction agreement; 1,2,3=development tertiles of specialist minus baseline top-two decision margin among disagreements",
    "kappas": [.25, .5, .75, .9], "epsilon_context": .03,
    "epsilon_mechanism": .01, "pseudocount_each_disagreement_outcome": .5,
    "agreement_support": [0],
    "inductive_comparator_coverage": "matched exactly to robust nominal development coverage, then frozen",
    "transductive_coverage": "exact pooled target expected coverage using target covariates only; no target labels",
    "transductive_disagreement_coverage": "also exact target disagreement-conditional coverage with agreement routing fixed to zero",
    "equal_budget_seeds": [11, 23, 37, 53, 71],
    "equal_budget_matching": "445 baseline labels, class counts exactly matching specialist batch 1, sampled across source batches 1--3",
    "audit_family_alpha": .05,
    "audit_family": "all inductive frozen policy gates at all kappas for one model pair; simultaneous conditional-cell Clopper-Pearson bounds under iid within audit batch",
    "temporal_inference": "per-batch and equal-batch summaries; no iid row confidence interval asserted for future-time performance",
    "radius_selection": "fixed before target labels; historical manuscript radii, no target tuning",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def margins(model, X):
    scores = np.asarray(model.decision_function(X))
    top = np.partition(scores, -2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def fit_model(X, y, indices):
    model = make_pipeline(StandardScaler(), SVC(C=10., gamma='scale',
                         class_weight='balanced', decision_function_shape='ovr',
                         cache_size=500))
    model.fit(X[indices], y[indices])
    return model


def contexts(pred_e, pred_b, relative_margin, boundaries):
    c = np.zeros(len(pred_e), dtype=int)
    dis = pred_e != pred_b
    c[dis] = 1 + np.searchsorted(boundaries, relative_margin[dis], side='right')
    return c


def threshold_design(score, coverage):
    """A frozen threshold with fractional tie probability; exact design mean."""
    score = np.asarray(score, float)
    if coverage <= 1e-12:
        return {'threshold': None, 'tie': 0., 'all': 0}
    if coverage >= 1 - 1e-12:
        return {'threshold': None, 'tie': 1., 'all': 1}
    s = np.sort(score)[::-1]
    target = float(coverage) * len(s)
    threshold = float(s[min(int(np.floor(target)), len(s) - 1)])
    above = np.count_nonzero(score > threshold)
    tied = np.count_nonzero(score == threshold)
    return {'threshold': threshold, 'tie': float((target - above) / tied), 'all': None}


def threshold_apply(score, design):
    if design['all'] is not None:
        return np.full(len(score), float(design['all']))
    score = np.asarray(score)
    return (score > design['threshold']).astype(float) + design['tie'] * (score == design['threshold'])


def nominal_gate(p, mu, coverage):
    fit = linprog(p * mu, A_eq=p[None, :], b_eq=[coverage],
                  bounds=[(0., 1.)] * len(p), method='highs')
    if not fit.success:
        raise RuntimeError(f'Nominal LP failed: {fit.message}')
    return np.clip(fit.x, 0, 1)


def exact_budget_robust_gate(p, pc, q, coverage, ec, em):
    """Transductive diagnostic: source robust objective, exact unlabeled budget."""
    m = len(p)
    def obj(x):
        return dual_value_grad(p, pc, Z_SUPPORT, x[:m], ec, em,
                               np.exp(x[m]), np.exp(x[m+1]))
    constraint = {'type': 'eq', 'fun': lambda x: float(q @ x[:m] - coverage),
                  'jac': lambda x: np.r_[q, 0., 0.]}
    candidates = []
    rng = np.random.default_rng(271828)
    for restart in range(4):
        gate = np.full(m, coverage) if restart == 0 else rng.random(m)
        current = float(q @ gate)
        if current > coverage:
            gate *= coverage / current
        else:
            gate += (1-gate) * (coverage-current) / max(1-current, 1e-12)
        result = minimize(lambda x: obj(x)[0], np.r_[gate, -1.5, -1.5],
                          jac=lambda x: obj(x)[1], method='SLSQP',
                          bounds=[(0.,1.)]*m + [(-10.,5.),(-10.,5.)],
                          constraints=[constraint],
                          options={'ftol':1e-10, 'maxiter':300})
        if np.isfinite(result.fun) and abs(q @ result.x[:m]-coverage) < 2e-7:
            r = np.clip(result.x[:m], 0, 1)
            candidates.append((robust_gap(p,pc,Z_SUPPORT,r,ec,em),r,result.success))
    if not candidates:
        raise RuntimeError('No feasible exact-budget robust gate')
    value, r, success = min(candidates, key=lambda v:v[0])
    return r, float(value), bool(success)


def cp_interval(k, n, alpha):
    if n == 0:
        return 0.,1.
    return (0. if k == 0 else float(beta.ppf(alpha/2,k,n-k+1)),
            1. if k == n else float(beta.ppf(1-alpha/2,k+1,n-k)))


def audit_rectangles(c, delta, alpha=.05):
    """Simultaneous joint p and conditional P(+/-) rectangle, one model pair.

    Uniform in r, so all finite or adaptive-to-these-intervals gates are covered
    under the stated iid audit law. Agreement contrast is structurally zero.
    It does not guarantee the future target is this audit law or in a KL ball.
    """
    m = 4
    individual = alpha / (m + 2*(m-1))
    plo, phi, ulo, uhi, n_c = [], [], [], [], []
    for j in range(m):
        a = delta[c == j]
        n_c.append(len(a))
        lower,upper = cp_interval(len(a),len(c),individual)
        plo.append(lower); phi.append(upper)
        if j == 0:
            ulo.append(0.);uhi.append(0.)
        else:
            lm,um = cp_interval(int(np.sum(a == -1)),len(a),individual)
            lp,up = cp_interval(int(np.sum(a == 1)),len(a),individual)
            ulo.append(lp-um);uhi.append(up-lm)
    return np.array(plo),np.array(phi),np.array(ulo),np.array(uhi),n_c


def rectangle_upper(plo,phi,conditional_upper,r):
    value = linprog(-r*conditional_upper, A_eq=np.ones((1,len(r))), b_eq=[1.],
                    bounds=list(zip(plo,phi)),method='highs')
    if not value.success:
        raise RuntimeError('Audit simplex rectangle infeasible')
    return float(-value.fun)


def metric_rows(frame, gate, pair, method, kappa, regime, design_coverage=None):
    rows = []
    for stratum, mask in [('pooled',np.ones(len(frame),bool))] + [
            (f'batch{b}',frame.batch.to_numpy()==b) for b in [8,9,10]]:
        if not np.any(mask):
            continue
        d=frame.loc[mask]; r=np.asarray(gate)[mask]
        be=d.error_b.to_numpy();ee=d.error_e.to_numpy();dis=d.disagree.to_numpy()
        risk=be+r*(ee-be)
        # Macro-class expected error is defined for random routing too.
        balanced_risk=float(np.mean([risk[d.y.to_numpy()==y].mean() for y in np.unique(d.y)]))
        rows.append({'pair':pair,'regime':regime,'method':method,'kappa':kappa,
                     'stratum':stratum,'n':len(d),'baseline_error':float(be.mean()),
                     'expert_error':float(ee.mean()),'policy_error':float(risk.mean()),
                     'paired_gap':float((r*(ee-be)).mean()),
                     'balanced_policy_error':balanced_risk,
                     'expert_coverage':float(r.mean()),
                     'disagreement_mass':float(dis.mean()),
                     'disagreement_coverage':float(r[dis].mean()) if np.any(dis) else 0.,
                     'development_coverage':design_coverage})
    batchrows=[x for x in rows if x['stratum']!='pooled']
    if batchrows:
        macro=dict(batchrows[0]);macro['stratum']='equal_batch_mean';macro['n']=len(frame)
        for key in ['baseline_error','expert_error','policy_error','paired_gap',
                    'balanced_policy_error','expert_coverage','disagreement_mass','disagreement_coverage']:
            macro[key]=float(np.mean([x[key] for x in batchrows]))
        rows.append(macro)
    return rows


def divergence_diagnostics(frame, p, pc, pair, split):
    count=np.bincount(frame.context,minlength=4).astype(float)
    q=count/count.sum()
    target_cond=np.zeros_like(pc)
    mechanism=0.
    for j in range(4):
        zz=frame.loc[frame.context==j,'delta'].to_numpy()
        if len(zz):
            target_cond[j]=np.array([(zz==z).mean() for z in Z_SUPPORT])
            mechanism+=q[j]*kl(target_cond[j],pc[j])
    dc=kl(q,p)
    return {'pair':pair,'split':split,'n':len(frame),'empirical_KL_context':dc,
            'empirical_KL_mechanism':mechanism,
            'inside_fixed_plugin_set':bool(dc<=CONFIG['epsilon_context'] and mechanism<=CONFIG['epsilon_mechanism']),
            'interpretation':'empirical diagnostic, not population containment certificate'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,default=BASE/'data/benchmarks/gas_sensor_drift_uci224/Dataset')
    parser.add_argument('--quick',action='store_true',help='main pair only; still all main target strata')
    args=parser.parse_args()
    data=args.data_dir
    if not data.is_dir():
        raise FileNotFoundError('Run code/download_benchmarks.py --datasets gas or specify --data-dir')
    OUT.mkdir(exist_ok=True)
    lock={**CONFIG,'created_utc':datetime.now(timezone.utc).isoformat(),
          'script_sha256':sha256(__file__),
          'data_sha256':{f'batch{b}.dat':sha256(data/f'batch{b}.dat') for b in range(1,11)},
          'versions':{'python':platform.python_version(),'numpy':np.__version__,
                      'scipy':scipy.__version__,'sklearn':sklearn.__version__},
          'quick':args.quick}
    # Written before loading labels or fitting any model, including future batches.
    write_json(OUT/'gas_protocol_lock.json',lock)
    t0=time.time()
    xs=[];ys=[];bs=[];ids=[]
    for b in range(1,11):
        xb,yb=load_svmlight_file(str(data/f'batch{b}.dat'),n_features=128)
        xs.append(xb.toarray());ys.append(yb.astype(int));bs.extend([b]*len(yb))
        ids.extend([f'b{b:02d}_{i:05d}' for i in range(len(yb))])
    X=np.concatenate(xs);y=np.concatenate(ys);batch=np.asarray(bs);ids=np.asarray(ids)
    source=np.flatnonzero(batch<=3);special=np.flatnonzero(batch==1)
    design_mask=np.isin(batch,[4,5,6]); audit_mask=batch==7; target_mask=batch>=8
    eval_mask=batch>=4;eval_idx=np.flatnonzero(eval_mask)
    design_eval=np.isin(batch[eval_mask],[4,5,6]); audit_eval=batch[eval_mask]==7; target_eval=batch[eval_mask]>=8
    pairs=[('history3275',source,None)]
    if not args.quick:
        for seed in CONFIG['equal_budget_seeds']:
            rng=np.random.default_rng(seed);chosen=[]
            for label in np.unique(y[special]):
                pool=source[y[source]==label]
                size=int(np.sum(y[special]==label))
                chosen.extend(rng.choice(pool,size=size,replace=False).tolist())
            pairs.append((f'equal445_seed{seed}',np.sort(chosen),seed))
    model_e=fit_model(X,y,special)
    pred_e=model_e.predict(X[eval_mask]);margin_e=margins(model_e,X[eval_mask])
    designs=[]
    for pair,baseline_indices,seed in pairs:
        model_b=fit_model(X,y,baseline_indices)
        pred_b=model_b.predict(X[eval_mask]);margin_b=margins(model_b,X[eval_mask])
        relative=margin_e-margin_b
        dis_dev=(pred_e!=pred_b)&design_eval
        boundaries=np.quantile(relative[dis_dev],[1/3,2/3])
        c=contexts(pred_e,pred_b,relative,boundaries)
        # Only development labels are read for gate construction.
        y_dev=y[eval_mask][design_eval]
        delta_dev=(pred_e[design_eval]!=y_dev).astype(int)-(pred_b[design_eval]!=y_dev).astype(int)
        cd=c[design_eval];counts=np.bincount(cd,minlength=4)
        if np.any(counts==0):
            raise RuntimeError('Empty development context: predefined m=4 partition cannot be estimated')
        p=counts/counts.sum();pc=np.zeros((4,3));pc[0,1]=1.
        mu=np.zeros(4)
        for j in range(1,4):
            zz=delta_dev[cd==j]
            raw=np.array([(zz==z).sum() for z in Z_SUPPORT],float)
            pc[j]=(raw+.5)/(raw.sum()+1.5);mu[j]=zz.mean()
        frozen=[]
        for kappa in CONFIG['kappas']:
            sol=solve_gate_worst_coverage(p,pc,Z_SUPPORT,kappa,ec=.03,em=.01,nstart=5)
            r=np.asarray(sol['gate']);s=float(p@r)
            nominal=nominal_gate(p,mu,s)
            conf=threshold_design(margin_e[design_eval],s)
            relative_rule=threshold_design(relative[design_eval],s)
            frozen.append({'kappa':kappa,'robust_gate':r.tolist(),
                           'empirical_gate':nominal.tolist(),'development_coverage':s,
                           'robust_plugin_gap':float(sol['robust']),
                           'robust_plugin_lower_coverage':float(sol['worst_coverage']),
                           'optimizer_success':bool(sol['success']),
                           'confidence_threshold':conf,'relative_margin_threshold':relative_rule})
        designs.append({'pair':pair,'seed':seed,'baseline_indices':np.asarray(baseline_indices),
                        'pred_b':pred_b,'margin_b':margin_b,'relative':relative,'context':c,
                        'boundaries':boundaries,'p':p,'pc':pc,'mu':mu,'frozen':frozen})
        print(f'Frozen {pair}: baseline labels={len(baseline_indices)}, contexts={counts.tolist()}',flush=True)
    serial=[]
    for d in designs:
        serial.append({'pair':d['pair'],'seed':d['seed'],
                       'specialist_training_ids':ids[special].tolist(),
                       'baseline_training_ids':ids[d['baseline_indices']].tolist(),
                       'development_boundaries':d['boundaries'].tolist(),
                       'p':d['p'].tolist(),'pc':d['pc'].tolist(),'empirical_mu':d['mu'].tolist(),
                       'frozen':d['frozen']})
    write_json(OUT/'gas_frozen_designs.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
               'status':'inductive models, contexts and gates frozen before audit and target label evaluation',
               'protocol_sha256':sha256(OUT/'gas_protocol_lock.json'),'designs':serial})
    # No model, context, radius, hyperparameter, or inductive gate is changed below.
    metrics=[];audits=[];context_rows=[];radii=[];gate_rows=[];prediction_frames=[]
    for d in designs:
        pair=d['pair'];c=d['context'];p=d['p'];pc=d['pc'];mu=d['mu']
        yy=y[eval_mask];be=(d['pred_b']!=yy).astype(int);ee=(pred_e!=yy).astype(int)
        frame=pd.DataFrame({'pair':pair,'id':ids[eval_mask],'batch':batch[eval_mask],
             'y':yy,'prediction_e':pred_e,'prediction_b':d['pred_b'],'margin_e':margin_e,
             'margin_b':d['margin_b'],'relative_margin':d['relative'],'context':c,
             'error_e':ee,'error_b':be,'delta':ee-be,'disagree':pred_e!=d['pred_b']})
        frame['split']=np.where(design_eval,'gate_design',np.where(audit_eval,'nominal_audit','target'))
        target=frame.loc[target_eval].copy(); audit=frame.loc[audit_eval].copy()
        # Split .05 across the contextual uniform family and eight score gates.
        plo,phi,ulo,uhi,nc=audit_rectangles(audit.context.to_numpy(),audit.delta.to_numpy(),alpha=.025)
        for split,part in [('gate_design',frame.loc[design_eval]),('nominal_audit',audit),
                           ('target_pooled',target)]+[(f'target_batch{b}',frame.loc[frame.batch==b]) for b in [8,9,10]]:
            radii.append(divergence_diagnostics(part,p,pc,pair,split))
            for j in range(4):
                group=part.loc[part.context==j]
                context_rows.append({'pair':pair,'split':split,'context':j,'n':len(group),
                    'minus':int((group.delta==-1).sum()),'zero':int((group.delta==0).sum()),
                    'plus':int((group.delta==1).sum()),
                    'empirical_mean':float(group.delta.mean()) if len(group) else None,
                    'reference_probability':float(p[j]),
                    'reference_conditional_minus':float(pc[j,0]),
                    'reference_conditional_zero':float(pc[j,1]),
                    'reference_conditional_plus':float(pc[j,2]),
                    'audit_mean_upper':float(uhi[j])})
        for method,r in [('baseline',np.zeros(len(frame))),('expert',np.ones(len(frame)))]:
            metrics.extend(metric_rows(target,r[target_eval],pair,method,None,'endpoints',None))
        q=np.bincount(target.context,minlength=4)/len(target)
        transductive_records=[]
        for f in d['frozen']:
            k=f['kappa'];s=f['development_coverage'];suffix=str(k).replace('.','p')
            full_gates={'robust':np.asarray(f['robust_gate'])[c],
                  'empirical_context':np.asarray(f['empirical_gate'])[c],
                  'random':np.full(len(frame),s),
                  'expert_confidence':threshold_apply(margin_e,f['confidence_threshold']),
                  'relative_margin':threshold_apply(d['relative'],f['relative_margin_threshold'])}
            for method,r in full_gates.items():
                frame[f'r_inductive_{method}_{suffix}']=r
                metrics.extend(metric_rows(target,r[target_eval],pair,method,k,'inductive',s))
                # A context rectangle is valid only for contextual gates. Fixed
                    # score thresholds get a direct paired-observation Hoeffding
                    # diagnostic with a union over eight score gates for this pair.
                if method in ['robust','empirical_context','random']:
                    rr=np.asarray(f['robust_gate']) if method=='robust' else np.asarray(f['empirical_gate']) if method=='empirical_context' else np.full(4,s)
                    upper=rectangle_upper(plo,phi,uhi,rr)
                    bound_kind='simultaneous_CP_context_rectangle'
                else:
                    obs=r[audit_eval]*audit.delta.to_numpy()
                    upper=float(min(1.,obs.mean()+np.sqrt(2*np.log(8/.025)/len(obs))))
                    bound_kind='Hoeffding_union_8_score_gates'
                audits.append({'pair':pair,'method':method,'kappa':k,'n':len(audit),
                    'audit_paired_gap':float((r[audit_eval]*audit.delta.to_numpy()).mean()),
                    'nominal_upper_bound':upper,'nominal_nonpositive':bool(upper<=0),
                    'bound_kind':bound_kind,'alpha_per_family':.05,
                    'scope':'conditional iid nominal audit-batch law only; no future-time certificate'})
                gate_rows.append({'pair':pair,'regime':'inductive','method':method,'kappa':k,
                    'development_coverage':float(r[design_eval].mean()),
                    'target_coverage':float(r[target_eval].mean()),
                    'plugin_robust_gap':f['robust_plugin_gap'] if method=='robust' else None,
                    'plugin_lower_coverage':f['robust_plugin_lower_coverage'] if method=='robust' else None,
                    'gate':json.dumps(f['robust_gate'] if method=='robust' else f['empirical_gate'] if method=='empirical_context' else [s]*4 if method=='random' else []),
                    'optimizer_success':f['optimizer_success'] if method=='robust' else True})
            # The next gates use target C, scores, and source mu; never target y.
            rt,value,success=exact_budget_robust_gate(p,pc,q,k,.03,.01)
            rn=nominal_gate(q,mu,k)
            tr_gates={'robust':rt[target.context.to_numpy()],
                 'empirical_context':rn[target.context.to_numpy()],
                 'random':np.full(len(target),k),
                 'expert_confidence':threshold_apply(target.margin_e.to_numpy(),threshold_design(target.margin_e.to_numpy(),k)),
                 'relative_margin':threshold_apply(target.relative_margin.to_numpy(),threshold_design(target.relative_margin.to_numpy(),k))}
            for method,r in tr_gates.items():
                if not np.isclose(r.mean(),k,atol=2e-7):
                    raise AssertionError('Transductive expected coverage is not matched')
                metrics.extend(metric_rows(target,r,pair,method,k,'target_unlabeled_budget',None))
                frame[f'r_target_budget_{method}_{suffix}']=np.nan
                frame.loc[target_eval,f'r_target_budget_{method}_{suffix}']=r
                gate_rows.append({'pair':pair,'regime':'target_unlabeled_budget','method':method,'kappa':k,
                    'development_coverage':None,'target_coverage':float(r.mean()),
                    'plugin_robust_gap':value if method=='robust' else None,
                    'plugin_lower_coverage':worst_coverage(p,rt,.03) if method=='robust' else None,
                    'gate':json.dumps(rt.tolist() if method=='robust' else rn.tolist() if method=='empirical_context' else [k]*4 if method=='random' else []),
                    'optimizer_success':success if method=='robust' else True})
            transductive_records.append({'kappa':k,'q_unlabeled':q.tolist(),'robust_gate':rt.tolist(),'empirical_gate':rn.tolist()})
            # Decision-changing coverage: apply the same optimization to the
            # conditional task D={pi_E != pi_B}; route no agreement examples.
            dt=target.disagree.to_numpy()
            p_dis=p[1:]/p[1:].sum();q_dis=q[1:]/q[1:].sum()
            rd,vd,success_d=exact_budget_robust_gate(p_dis,pc[1:],q_dis,k,.03,.01)
            rdn=nominal_gate(q_dis,mu[1:],k)
            cd_target=target.context.to_numpy()[dt]-1
            dis_gates={'robust':rd[cd_target],
                 'empirical_context':rdn[cd_target],
                 'random':np.full(np.count_nonzero(dt),k),
                 'expert_confidence':threshold_apply(target.margin_e.to_numpy()[dt],threshold_design(target.margin_e.to_numpy()[dt],k)),
                 'relative_margin':threshold_apply(target.relative_margin.to_numpy()[dt],threshold_design(target.relative_margin.to_numpy()[dt],k))}
            for method,rr in dis_gates.items():
                r=np.zeros(len(target));r[dt]=rr
                if not np.isclose(rr.mean(),k,atol=2e-7):
                    raise AssertionError('Transductive disagreement coverage is not matched')
                metrics.extend(metric_rows(target,r,pair,method,k,'target_unlabeled_disagreement_budget',None))
                frame[f'r_disagreement_budget_{method}_{suffix}']=np.nan
                frame.loc[target_eval,f'r_disagreement_budget_{method}_{suffix}']=r
                gate_rows.append({'pair':pair,'regime':'target_unlabeled_disagreement_budget','method':method,'kappa':k,
                    'development_coverage':None,'target_coverage':float(r.mean()),
                    'target_disagreement_coverage':float(rr.mean()),
                    'plugin_robust_gap':vd if method=='robust' else None,
                    'plugin_lower_coverage':worst_coverage(p_dis,rd,.03) if method=='robust' else None,
                    'gate':json.dumps(np.r_[0,rd].tolist() if method=='robust' else np.r_[0,rdn].tolist() if method=='empirical_context' else [0]+[k]*3 if method=='random' else []),
                    'optimizer_success':success_d if method=='robust' else True})
        prediction_frames.append(frame)
        print(f'Evaluated {pair}; elapsed {time.time()-t0:.1f}s',flush=True)
    pd.DataFrame(metrics).to_csv(OUT/'gas_metrics.csv',index=False)
    pd.DataFrame(audits).to_csv(OUT/'gas_audit_nominal.csv',index=False)
    pd.DataFrame(context_rows).to_csv(OUT/'gas_context_counts.csv',index=False)
    pd.DataFrame(radii).to_csv(OUT/'gas_radius_diagnostics.csv',index=False)
    pd.DataFrame(gate_rows).to_csv(OUT/'gas_gates.csv',index=False)
    predictions=pd.concat(prediction_frames,ignore_index=True)
    predictions.to_csv(OUT/'gas_predictions.csv.gz',index=False,compression='gzip')
    counts=pd.DataFrame({'batch':batch,'class':y}).groupby(['batch','class']).size().rename('n').reset_index()
    counts.to_csv(OUT/'gas_batch_class_counts.csv',index=False)
    validation={
       'all_expected_gates_in_unit_interval': bool(all(predictions[col].dropna().between(-1e-10,1+1e-10).all() for col in predictions if col.startswith('r_'))),
       'structural_agreement_delta_zero':bool((predictions.loc[predictions.context==0,'delta']==0).all()),
       'source_design_audit_target_disjoint_batches':True,
       'all_inductive_comparators_development_coverage_matched':bool(all(abs(row['development_coverage']-f['development_coverage'])<1e-7 for row in gate_rows if row['regime']=='inductive' for d in designs if d['pair']==row['pair'] for f in d['frozen'] if f['kappa']==row['kappa'])),
       'all_transductive_pooled_coverages_matched':bool(all(abs(row['target_coverage']-row['kappa'])<2e-7 for row in gate_rows if row['regime']=='target_unlabeled_budget')),
       'all_transductive_disagreement_coverages_matched':bool(all(abs(row['target_disagreement_coverage']-row['kappa'])<2e-7 for row in gate_rows if row['regime']=='target_unlabeled_disagreement_budget')),
       'all_equal_budget_class_histograms_match':bool(all(np.array_equal(np.bincount(y[d['baseline_indices']]),np.bincount(y[special])) for d in designs if d['seed'] is not None)),
       'elapsed_seconds':time.time()-t0,
       'protocol_sha256':sha256(OUT/'gas_protocol_lock.json'),
       'frozen_designs_sha256':sha256(OUT/'gas_frozen_designs.json'),
    }
    if not all(v for key,v in validation.items() if key.startswith(('all_','structural_','source_'))):
        raise AssertionError(validation)
    write_json(OUT/'gas_validation.json',validation)
    print(json.dumps(validation,indent=2),flush=True)


if __name__=='__main__':
    main()
