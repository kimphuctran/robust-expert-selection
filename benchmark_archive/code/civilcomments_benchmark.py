"""CivilComments-WILDS v1.0: frozen paired classifiers and selective transfer.

Uses the official article-separated splits. Test identity annotations and labels
are evaluation metadata, never routing inputs. Primary routing is inductive;
the explicitly named target-budget analysis uses unlabelled target scores only.
All randomised losses are exact conditional expectations, not sampled coins.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import linprog
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from core import robust_gap, solve_gate_worst_coverage, solve_gate, worst_coverage

ROOT = Path(__file__).resolve().parents[1]
IDENTITIES = ['male', 'female', 'LGBTQ', 'christian', 'muslim',
              'other_religions', 'black', 'white']
CONFIG = {
    'dataset': 'CivilComments-WILDS v1.0',
    'seed_list': [17, 29, 43],
    'vocabulary': {'analyzer': 'word', 'ngram_range': [1, 2],
                   'max_features': 100000, 'min_df': 3, 'sublinear_tf': True},
    'classifier': {'loss': 'log_loss', 'alpha': 1e-5, 'max_iter': 30,
                   'tol': 1e-4, 'average': True},
    'baseline': 'unweighted empirical risk',
    'expert': 'inverse-class-frequency weighted empirical risk',
    'policy_train': 'all official training comments; same labels and vocabulary',
    'validation_partition': 'SHA256(article_id) first eight bytes modulo 2',
    'gate_context': 'terciles of expert-minus-baseline confidence among disagreements',
    'agreement_action': 'baseline; exact paired contrast zero',
    'coverage_denominator': 'comments on which the frozen classifiers disagree',
    'conditional_pseudocount_per_feasible_cost': 0.5,
    'kl_context_radius': 0.03,
    'kl_mechanism_radius': 0.01,
    'disagreement_coverage_grid': [0.25, 0.5, 0.75],
    'main_reporting_seed': 17,
    'main_reporting_kappa': 0.5,
    'article_bootstrap_replicates': 1000,
    'article_bootstrap_seed': 20261126,
    'bootstrap_interpretation': 'percentile sensitivity under exchangeable independent articles',
    'test_protocol': 'official full test split, fixed policies and inductive gates',
    'secondary_protocol': 'label-free target-budget matching on disagreements',
    'target_metrics': ['overall expected error', 'official sixteen-group minimum accuracy',
                       'paired error difference', 'overall and disagreement expert coverage'],
}


def log(*args):
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'), *args, flush=True)


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def article_fold(article_id):
    b = hashlib.sha256(str(int(article_id)).encode('ascii')).digest()
    return int.from_bytes(b[:8], 'big') % 2


def rank_rule(scores, coverage):
    """A threshold plus tie probability with exact empirical expected coverage."""
    scores = np.asarray(scores, float)
    if not len(scores):
        raise ValueError('empty score population')
    if coverage <= 0:
        return (float('inf'), 0.)
    if coverage >= 1:
        return (float('-inf'), 1.)
    target = coverage * len(scores)
    threshold = np.sort(scores)[::-1][min(int(np.floor(target)), len(scores)-1)]
    above = np.count_nonzero(scores > threshold)
    ties = np.count_nonzero(scores == threshold)
    fraction = float(np.clip((target-above)/ties, 0, 1))
    return (float(threshold), fraction)


def apply_rule(scores, rule):
    t, a = rule
    return (np.asarray(scores) > t).astype(float) + a * (np.asarray(scores) == t)


def exact_context_gate(p, mu, coverage):
    sol = linprog(p * mu, A_eq=[p], b_eq=[coverage], bounds=[(0, 1)]*len(p), method='highs')
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.clip(sol.x, 0, 1)


def solve_exact_robust(p, pc, target_q, kappa, ec, em):
    """Fit source robust risk at an exact label-free target coverage budget."""
    from scipy.optimize import minimize
    from core import dual_value_grad
    m = len(p)
    def fun(x):
        return dual_value_grad(p, pc, [-1., 1.], x[:m], ec, em,
                               np.exp(x[m]), np.exp(x[m+1]))
    best = None
    for temperature in [-1., -2.5, 0.]:
        sol = minimize(lambda x: fun(x)[0], np.r_[np.full(m, kappa), temperature, temperature],
                       jac=lambda x: fun(x)[1], method='SLSQP',
                       bounds=[(0,1)]*m + [(-10,5),(-10,5)],
                       constraints=[{'type':'eq', 'fun':lambda x: target_q@x[:m]-kappa,
                                     'jac':lambda x: np.r_[target_q, 0., 0.]}],
                       options={'ftol':1e-10, 'maxiter':300})
        if np.isfinite(sol.fun) and abs(target_q@sol.x[:m]-kappa) < 1e-7:
            if best is None or sol.fun < best.fun:
                best = sol
    if best is None:
        raise RuntimeError('exact target-budget robust solve failed')
    return np.clip(best.x[:m],0,1)


def metrics_row(y, pred_b, pred_e, weights, identities, extra):
    lb = (pred_b != y).astype(float)
    le = (pred_e != y).astype(float)
    loss = lb + weights*(le-lb)
    disagreement = pred_b != pred_e
    group_rows = []
    for g, name in enumerate(IDENTITIES):
        for label in [0,1]:
            subset = identities[:,g] & (y == label)
            if not subset.any():
                continue
            group_rows.append({**extra, 'identity':name, 'label':label,
                               'n':int(subset.sum()), 'accuracy':float(1-loss[subset].mean()),
                               'expert_coverage':float(weights[subset].mean()),
                               'paired_difference':float((loss-lb)[subset].mean())})
    weakest = min(group_rows, key=lambda x:x['accuracy'])
    row = {**extra, 'n':len(y), 'error':float(loss.mean()),
           'paired_difference':float((loss-lb).mean()),
           'expert_coverage':float(weights.mean()),
           'disagreement_coverage':float(weights[disagreement].mean()),
           'disagreement_rate':float(disagreement.mean()),
           'worst_group_accuracy':weakest['accuracy'],
           'worst_group':weakest['identity']+'/'+str(weakest['label'])}
    return row, group_rows, loss


def article_bootstrap(losses, baseline_loss, article_ids, replicates=1000, seed=20261126):
    """Paired cluster resampling; ratio targets the comment-weighted risk."""
    _, inv = np.unique(article_ids, return_inverse=True)
    count = np.bincount(inv).astype(float)
    names = list(losses)
    differences = np.column_stack([np.bincount(inv, weights=losses[n]-baseline_loss)
                                  for n in names])
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, len(names)))
    n = len(count)
    for j in range(replicates):
        sampled = rng.integers(0, n, size=n)
        multiplicities = np.bincount(sampled, minlength=n)
        draws[j] = (multiplicities @ differences) / (multiplicities @ count)
    return {name:(float(np.quantile(draws[:,i],.025)),
                  float(np.quantile(draws[:,i],.975))) for i,name in enumerate(names)}


def run(args):
    out = ROOT/'results'
    out.mkdir(exist_ok=True)
    spec = dict(CONFIG)
    spec['written_utc'] = datetime.now(timezone.utc).isoformat()
    spec['source_code_sha256'] = digest_file(Path(__file__))
    spec['input_sha256'] = digest_file(args.data)
    spec['versions'] = {'python':platform.python_version(), 'numpy':np.__version__,
                        'scipy':scipy.__version__, 'pandas':pd.__version__, 'sklearn':sklearn.__version__}
    spec_path = out/'civilcomments_protocol.json'
    if not args.use_cached_predictions:
        spec_path.write_text(json.dumps(spec,indent=2)+'\n')
    else:
        if not spec_path.exists():
            raise RuntimeError('Cached predictions require their retained protocol')
        original_spec = json.loads(spec_path.read_text())
        if original_spec.get('input_sha256') != spec['input_sha256']:
            raise RuntimeError('Cached predictions refer to different input bytes')
        for key, value in CONFIG.items():
            if original_spec.get(key) != value:
                raise RuntimeError('Cached configuration mismatch: ' + key)
    (out/'civilcomments_analysis_provenance.json').write_text(json.dumps({
        'analysis_utc':datetime.now(timezone.utc).isoformat(),
        'source_code_sha256':spec['source_code_sha256'],
        'protocol_sha256':digest_file(spec_path),
        'cached_predictions':args.use_cached_predictions},indent=2)+'\n')
    columns = ['id','article_id','comment_text','split','toxicity']+IDENTITIES
    d = pd.read_csv(args.data, usecols=columns)
    d['comment_text'] = d.comment_text.fillna('')
    train = d.split.eq('train').to_numpy()
    val = d.split.eq('val').to_numpy()
    test = d.split.eq('test').to_numpy()
    assert tuple(map(int,[train.sum(),val.sum(),test.sum()])) == (269038,45180,133782)
    article_sets = [set(d.loc[mask,'article_id']) for mask in [train,val,test]]
    assert not any(article_sets[i]&article_sets[j] for i in range(3) for j in range(i))
    fold_map = {x:article_fold(x) for x in article_sets[1]}
    fold = d.article_id.map(fold_map).fillna(-1).to_numpy()
    gate = val & (fold==0)
    audit = val & (fold==1)
    y_all = (d.toxicity.to_numpy() >= .5).astype(np.int8)
    eval_mask = val|test
    ev = d.loc[eval_mask].copy().reset_index(drop=True)
    y = y_all[eval_mask]
    is_gate = gate[eval_mask]
    is_audit = audit[eval_mask]
    is_test = test[eval_mask]
    identities = ev[IDENTITIES].to_numpy() >= .5
    seen_text = ev.comment_text.isin(set(d.loc[train,'comment_text'])).to_numpy()
    log('splits', {'train':int(train.sum()),'gate':int(gate.sum()),'audit':int(audit.sum()),
                   'test':int(test.sum()),'gate_articles':len(set(d.loc[gate,'article_id'])),
                   'audit_articles':len(set(d.loc[audit,'article_id']))})
    split_counts = {'train':int(train.sum()),'gate':int(gate.sum()),'audit':int(audit.sum()),
                    'test':int(test.sum()),'gate_articles':len(set(d.loc[gate,'article_id'])),
                    'audit_articles':len(set(d.loc[audit,'article_id'])),
                    'test_articles':len(article_sets[2]),'test_seen_training_text':int(seen_text[is_test].sum())}
    (out/'civilcomments_splits.json').write_text(json.dumps(split_counts,indent=2)+'\n')
    if not args.use_cached_predictions:
        log('fitting source-only word vocabulary')
        vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_features=100000,
                                     sublinear_tf=True, dtype=np.float32)
        x_train = vectorizer.fit_transform(d.loc[train,'comment_text'])
        log('training sparse matrix',x_train.shape, x_train.nnz)
        x_eval = vectorizer.transform(ev.comment_text)
        log('evaluation sparse matrix',x_eval.shape,x_eval.nnz)
        y_train = y_all[train]
    rows, grows, gate_rows, drift_rows, audit_rows, training_rows = [], [], [], [], [], []
    bootstrap_loss = {'test':{},'audit':{}}
    bootstrap_baseline = {}
    for seed in CONFIG['seed_list']:
        cache = out/f'civilcomments_predictions_seed{seed}.npz'
        if args.use_cached_predictions:
            saved = np.load(cache)
            assert np.array_equal(saved['ids'],ev.id.to_numpy())
            prob_b,prob_e = saved['prob_b'],saved['prob_e']
        else:
            probabilities=[]
            for role,cw in [('baseline',None),('expert','balanced')]:
                clf = SGDClassifier(loss='log_loss', alpha=1e-5, max_iter=30, tol=1e-4,
                                    average=True, class_weight=cw, random_state=seed)
                start=perf_counter()
                clf.fit(x_train,y_train)
                prob=clf.predict_proba(x_eval)[:,1].astype(float)
                probabilities.append(prob)
                training_rows.append({'seed':seed,'role':role,'n_train':len(y_train),
                                      'features':x_train.shape[1], 'iterations':int(clf.n_iter_),
                                      'seconds':perf_counter()-start})
                log('fitted',seed,role,'iterations',clf.n_iter_)
            prob_b,prob_e=probabilities
            np.savez_compressed(cache, ids=ev.id.to_numpy(),article_id=ev.article_id.to_numpy(),
                                y=y, identities=identities, gate=is_gate,audit=is_audit,test=is_test,
                                seen_training_text=seen_text,prob_b=prob_b,prob_e=prob_e)
        pb=(prob_b>=.5).astype(np.int8);pe=(prob_e>=.5).astype(np.int8)
        disagreement=pb!=pe
        confidence_b=np.maximum(prob_b,1-prob_b)
        confidence_e=np.maximum(prob_e,1-prob_e)
        relative=confidence_e-confidence_b
        edges=np.quantile(relative[is_gate&disagreement],[1/3,2/3])
        context=np.searchsorted(edges,relative,side='right')
        dev=is_gate&disagreement
        z=(pe!=y).astype(int)-(pb!=y).astype(int)
        assert np.all(np.isin(z[disagreement],[-1,1]))
        n=np.bincount(context[dev],minlength=3)
        p=n/n.sum()
        counts=np.array([[np.sum(dev&(context==c)&(z==v)) for v in [-1,1]] for c in range(3)])
        pc=(counts+.5)/(n[:,None]+1)
        mu=np.array([z[dev&(context==c)].mean() for c in range(3)])
        gates={}
        for kappa in CONFIG['disagreement_coverage_grid']:
            result=solve_gate_worst_coverage(p,pc,[-1.,1.],kappa,ec=.03,em=.01,nstart=5,seed=seed)
            rr=result['gate']
            if worst_coverage(p,rr,.03)<kappa-1e-7:
                raise RuntimeError('infeasible robust gate')
            matching=float(p@rr)
            nominal=exact_context_gate(p,mu,matching)
            candidates=[]
            for bits in range(8):
                r=np.array([(bits>>j)&1 for j in range(3)],float)
                if worst_coverage(p,r,.03)>=kappa-1e-8:
                    candidates.append((robust_gap(p,pc,[-1.,1.],r,.03,.01),r))
            deterministic=min(candidates,key=lambda a:a[0])[1]
            methods={
                'TRIT':rr[context]*disagreement,
                'Empirical':nominal[context]*disagreement,
                'Confidence':apply_rule(confidence_e,rank_rule(confidence_e[dev],matching))*disagreement,
                'Relative confidence':apply_rule(relative,rank_rule(relative[dev],matching))*disagreement,
                'Uniform':np.full(len(y),matching)*disagreement,
                'TRIT deterministic':deterministic[context]*disagreement,
            }
            for method,weights in methods.items():
                gates[('inductive',kappa,method)]=weights
            for c in range(3):
                gate_rows.append({'seed':seed,'kappa':kappa,'context':c,'n_development':int(n[c]),
                                  'reference_p':p[c],'minus_probability':pc[c,0],
                                  'empirical_paired_mean':mu[c],'gate':rr[c],
                                  'empirical_gate':nominal[c],'deterministic_gate':deterministic[c],
                                  'robust_conditional_gap':result['robust'],
                                  'worst_conditional_coverage':result['worst_coverage'],
                                  'development_conditional_coverage':matching,
                                  'solver_success':bool(result['success']),
                                  'edge_1':edges[0],'edge_2':edges[1]})
        # All source-fitted policies, contexts and inductive gates now fixed.
        (out/f'civilcomments_gate_lock_seed{seed}.json').write_text(json.dumps({
            'seed':seed,'locked_utc':datetime.now(timezone.utc).isoformat(),
            'edges':edges.tolist(),'reference_p':p.tolist(),'reference_pc':pc.tolist(),
            'gate_rows':[r for r in gate_rows if r['seed']==seed]},indent=2)+'\n')
        # Explicitly separate target-unlabelled budget matching from inductive routing.
        target_dis=is_test&disagreement
        q=np.bincount(context[target_dis],minlength=3)/target_dis.sum()
        for kappa in CONFIG['disagreement_coverage_grid']:
            r=solve_exact_robust(p,pc,q,kappa,.03,.01)
            nominal=exact_context_gate(q,mu,kappa)
            for method,weights in {
                'TRIT':r[context]*disagreement,
                'Empirical':nominal[context]*disagreement,
                'Confidence':apply_rule(confidence_e,rank_rule(confidence_e[target_dis],kappa))*disagreement,
                'Relative confidence':apply_rule(relative,rank_rule(relative[target_dis],kappa))*disagreement,
                'Uniform':np.full(len(y),kappa)*disagreement,
            }.items():
                assert abs(weights[target_dis].mean()-kappa)<1e-7
                gates[('target_budget',kappa,method)]=weights
        gates[('inductive',0.,'Baseline')]=np.zeros(len(y))
        gates[('inductive',1.,'Expert')]=np.ones(len(y))
        # Outcome calculations are downstream of the policy and gate locks.
        for split,subset in [('audit',is_audit),('test',is_test),('test_unseen_text',is_test&~seen_text)]:
            if seed==CONFIG['main_reporting_seed'] and split in bootstrap_loss:
                bootstrap_baseline[split]=(pb[subset]!=y[subset]).astype(float)
            for (protocol,kappa,method),weights in gates.items():
                if protocol=='target_budget' and split!='test':
                    continue
                extra={'seed':seed,'split':split,'protocol':protocol,'kappa':kappa,'method':method}
                row,groups,loss=metrics_row(y[subset],pb[subset],pe[subset],weights[subset],identities[subset],extra)
                rows.append(row);grows.extend(groups)
                if seed==17 and split in bootstrap_loss and protocol=='inductive' and (kappa==.5 or method in ['Baseline','Expert']):
                    bootstrap_loss[split][method]=loss
            sd=subset&disagreement
            qt=np.bincount(context[sd],minlength=3)/sd.sum()
            cond=[]
            for c in range(3):
                sub=sd&(context==c)
                probs=np.array([(z[sub]==v).mean() for v in [-1,1]]) if sub.any() else pc[c]
                mask=probs>0
                cond.append(float(np.sum(probs[mask]*np.log(probs[mask]/pc[c,mask]))))
            positive=qt>0
            dc=float(np.sum(qt[positive]*np.log(qt[positive]/p[positive])))
            dm=float(qt@cond)
            drift_rows.append({'seed':seed,'split':split,'context_kl':dc,'mechanism_kl':dm,
                               'inside_nominal_radii':dc<=.03 and dm<=.01,
                               'disagreement_rate':float(disagreement[subset].mean())})
        log('evaluated frozen seed',seed)
    if not args.use_cached_predictions:
        pd.DataFrame(training_rows).to_csv(out/'civilcomments_training.csv',index=False)
    ci_rows=[]
    for split,losses in bootstrap_loss.items():
        subset=is_test if split=='test' else is_audit
        log('article bootstrap',split)
        cis=article_bootstrap(losses,bootstrap_baseline[split],ev.loc[subset,'article_id'].to_numpy())
        for name,(lo,hi) in cis.items():
            ci_rows.append({'seed':17,'split':split,'protocol':'inductive','method':name,
                            'kappa':.5 if name not in ['Baseline','Expert'] else float(name=='Expert'),
                            'paired_lower_95':lo,'paired_upper_95':hi,
                            'n_articles':len(np.unique(ev.loc[subset,'article_id'])),
                            'replicates':1000})
    for name,data in [('summary',rows),('groups',grows),('gates',gate_rows),('shift',drift_rows),('paired_ci',ci_rows)]:
        pd.DataFrame(data).to_csv(out/f'civilcomments_{name}.csv',index=False)
    summary=pd.DataFrame(rows)
    log('PRIMARY seed17, kappa_D=.5, official test')
    print(summary[(summary.seed==17)&(summary.split=='test')&(summary.protocol=='inductive')&
                  ((summary.kappa==.5)|summary.method.isin(['Baseline','Expert']))].to_string(index=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=ROOT/'data/benchmarks/civilcomments_v1.0/all_data_with_identities.csv')
    ap.add_argument('--use-cached-predictions',action='store_true')
    run(ap.parse_args())
