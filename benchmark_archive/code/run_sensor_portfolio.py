"""Frozen shared-adversary portfolio replay on chronological sensor batches.

Run --phase development before --phase targets.  Model matrices are produced by
run_sensor_portfolio_models.py.  Development chooses a reference window using
only the permanent DESIGN role; held-out audit roles never select the method.
All target cohorts have been studied previously: this is exploratory replay.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd

from portfolio_core import solve_portfolio_gate,robust_risk,optimum_bracket,separate_adversary_gate
from portfolio_audit import screen_policy

BASE=Path(__file__).resolve().parents[1]
MODELS=BASE/'results/sensor_portfolio_models'
OUT=BASE/'results/sensor_portfolio'
CONFIG={
 'status':'exploratory chronological replay on previously examined target cohorts',
 'context':'three baseline-margin terciles among union disagreements; thresholds fitted on past design role only',
 'expert_choice':'private randomized choice independent of outcome given frozen context and input mapping',
 'context_radius':.03,'mechanism_radius':.01,'required_disagreement_coverage':.50,
 'conditional_prior_total_mass':1.,'context_prior_per_cell':.5,
 'reference_window_candidates':[2,4],
 'reference_window_selection':'mean next-batch DESIGN-role error over prequential stages5-7; smaller window wins exact ties',
 'development_stage4':'baseline fallback; no independent past reference from batches4+ exists',
 'target_batches':[8,9,10],'seed':2026112708,
 'audit_delta_all_stages':.05,
 'audit':'conditional scalar DKW confidence band for7 frozen policies; marginal Clopper-Pearson box; half delta to each part',
 'audit_scope':'conditional iid reference sensitivity; no established inclusion of natural future law',
 'candidate_methods':['shared_robust','separate_robust','empirical_matched','confidence_matched',
                      'uniform_matched','design_selected_single_matched','development_selected_single'],
 'matching':'first six candidates have identical contextwise probability of non-baseline use; selected development single uses full activity',
 'outcome_support':'all physically feasible shared-baseline zero-one contrast profiles: zero or a nonempty same-sign subset',
 'future_rule':'write gate and audit lock before opening each target prediction matrix',
 'no_new_labels':True,
}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def stamp():return datetime.now(timezone.utc).isoformat()
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
    raise TypeError(type(x).__name__)
def write(path,obj):Path(path).write_text(json.dumps(obj,indent=2,default=serial,allow_nan=False)+'\n')
def load(path):
    with np.load(path,allow_pickle=False) as d:return {k:d[k].copy() for k in d.files}
def subset(d,mask):
    return {k:(v[mask] if k not in ['model_names','classes'] else v.copy()) for k,v in d.items()}
def disagreement(d):return np.any(d['prediction_experts']!=d['prediction_baseline'][:,None],axis=1)
def context(d,boundaries):return np.searchsorted(boundaries,d['margin_baseline'],side='right')
def support(j):
    pos=np.array([v for v in itertools.product([0.,1.],repeat=j) if any(v)])
    return np.vstack([np.zeros((1,j)),pos,-pos])


def reference(d,stage,window):
    keep=(d['role']=='design')&(d['batch']>=max(4,stage-window))&(d['batch']<stage)
    design=subset(d,keep)
    assert np.all(design['role']=='design') and np.all(design['batch']<stage)
    use=disagreement(design)
    margins=design['margin_baseline'][use]
    boundaries=np.quantile(margins,[1/3,2/3]) if len(margins) else np.array([0.,0.])
    c=context(design,boundaries)[use]
    z=support(len(d['model_names']));lookup={tuple(v):i for i,v in enumerate(z)}
    counts=np.zeros((3,len(z)))
    for cc,zz in zip(c,design['paired_cost'][use]):counts[cc,lookup[tuple(zz)]]+=1
    cell_counts=counts.sum(1)
    p=(cell_counts+CONFIG['context_prior_per_cell'])/(cell_counts.sum()+3*CONFIG['context_prior_per_cell'])
    pc=(counts+CONFIG['conditional_prior_total_mass']/len(z))/(cell_counts[:,None]+CONFIG['conditional_prior_total_mass'])
    return {'p':p,'pc':pc,'z':z,'boundaries':boundaries,'design':design,
            'counts':counts,'reference_ids':design['id'].tolist()}


def gate_weights(d,gate,boundaries):
    out=gate[context(d,boundaries)].copy();out[~disagreement(d)]=0
    return out


def expected_error(d,weights):return d['error_baseline']+np.sum(weights*d['paired_cost'],axis=1)


def develop():
    OUT.mkdir(exist_ok=True)
    write(OUT/'protocol.json',{**CONFIG,'created_utc':stamp(),'runner_sha256':sha(__file__),
       'core_sha256':sha(BASE/'code/portfolio_core.py'),'audit_sha256':sha(BASE/'code/portfolio_audit.py')})
    rows=[]
    for window in CONFIG['reference_window_candidates']:
        for stage in [5,6,7]:
            ref=reference(load(MODELS/f'stage_{stage:02d}_reference.npz'),stage,window)
            sol=solve_portfolio_gate(ref['p'],ref['pc'],ref['z'],kappa=.5,ec=.03,em=.01,nstart=4)
            # A development observation is used only after the gate is fitted.
            dev=load(MODELS/f'stage_{stage:02d}_development.npz')
            dev=subset(dev,dev['role']=='design')
            w=gate_weights(dev,sol['gate'],ref['boundaries'])
            rows.append({'window':window,'stage':stage,'n':len(dev['id']),
                'error':float(expected_error(dev,w).mean()),'baseline_error':float(dev['error_baseline'].mean()),
                'design_disagreements':int(ref['counts'].sum()),'risk':sol['robust'],
                'risk_gap':sol['risk_gap'],'used_roles':'design',
                'gate':json.dumps(sol['gate'].tolist()),'boundaries':json.dumps(ref['boundaries'].tolist())})
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'development_window_comparison.csv',index=False)
    scores=frame.groupby('window').error.mean()
    selected=int(min(scores.index,key=lambda w:(scores[w],w)))
    lock={'selected_window':selected,'scores':{str(k):float(v) for k,v in scores.items()},
        'selection_records':int(frame[frame.window==selected].n.sum()),'uses_audit_labels':False,
        'target_matrices_opened':False,'locked_utc':stamp(),
        'runner_sha256':sha(__file__),'core_sha256':sha(BASE/'code/portfolio_core.py'),
        'development_prediction_sha256':{str(s):sha(MODELS/f'stage_{s:02d}_development.npz') for s in [5,6,7]}}
    write(OUT/'selected_reference_window.json',lock)
    print(json.dumps(lock,indent=2))


def confidence_weights(d,ref,activity):
    design=ref['design'];j=len(d['model_names'])
    ranks=np.zeros((len(d['id']),j))
    for e in range(j):
        past=np.sort(design['margin_experts'][:,e])
        ranks[:,e]=np.searchsorted(past,d['margin_experts'][:,e],side='right')/max(1,len(past))
    winner=np.argmax(ranks,axis=1)
    w=np.zeros_like(ranks);w[np.arange(len(w)),winner]=activity[context(d,ref['boundaries'])]
    w[~disagreement(d)]=0
    return w


def metrics(d,weights,method,stage,accepted=None):
    loss=expected_error(d,weights);use=disagreement(d)
    return {'stage':stage,'method':method,'n':len(loss),'expected_errors':float(loss.sum()),
       'expected_error':float(loss.mean()),'paired_gap':float((loss-d['error_baseline']).mean()),
       'balanced_error':float(np.mean([loss[d['y']==c].mean() for c in np.unique(d['y'])])),
       'overall_expert_coverage':float(weights.sum(1).mean()),
       'disagreement_expert_coverage':float(weights.sum(1)[use].mean()) if np.any(use) else 0.,
       'fraction_mixed_rows':float((np.sum(weights>1e-7,axis=1)>1).mean()),'audit_accepts':accepted}


def evaluate():
    lock=json.loads((OUT/'selected_reference_window.json').read_text())
    if lock['runner_sha256']!=sha(__file__) or lock['core_sha256']!=sha(BASE/'code/portfolio_core.py'):
        raise RuntimeError('Source changed after development lock; regenerate development with reason recorded')
    window=lock['selected_window']
    selected=json.loads((MODELS/'selected_single_expert.json').read_text())
    # The model-preparation selector records the same named winner explicitly.
    selected_name=selected['selected_model']
    all_rows=[];pred_rows=[];audits=[];diagnostics=[];checks=[]
    for stage in CONFIG['target_batches']:
        start=time.monotonic()
        past=load(MODELS/f'stage_{stage:02d}_reference.npz')
        ref=reference(past,stage,window);p,pc,z=ref['p'],ref['pc'],ref['z'];j=z.shape[1]
        sol=solve_portfolio_gate(p,pc,z,kappa=.5,ec=.03,em=.01)
        bracket=optimum_bracket(p,pc,z,sol['gate'],kappa=.5,ec=.03,em=.01,tolerance=2e-5,max_steps=80)
        r=bracket['gate'];activity=r.sum(1)
        gates={'shared_robust':r,
            'separate_robust':separate_adversary_gate(p,pc,z,activity,ec=.03,em=.01),
            'uniform_matched':np.repeat((activity/j)[:,None],j,axis=1)}
        empirical=np.zeros_like(r);empirical[np.arange(3),np.argmin(pc@z,axis=1)]=activity
        gates['empirical_matched']=empirical
        single_risks=[]
        for e in range(j):single_risks.append(robust_risk(p,pc,activity[:,None]*z[None,:,e],.03,.01)['upper'])
        e=int(np.argmin(single_risks));single=np.zeros_like(r);single[:,e]=activity
        gates['design_selected_single_matched']=single
        selected_idx=list(past['model_names']).index(selected_name)
        full_single=np.zeros_like(r);full_single[:,selected_idx]=1
        gates['development_selected_single']=full_single
        audit=subset(past,(past['role']=='audit')&(past['batch']>=max(4,stage-window))&(past['batch']<stage))
        c=context(audit,ref['boundaries']);d=disagreement(audit)
        decisions={}
        for method in CONFIG['candidate_methods']:
            if method=='confidence_matched':w=confidence_weights(audit,ref,activity);a=activity
            else:w=gate_weights(audit,gates[method],ref['boundaries']);a=gates[method].sum(1)
            g=np.sum(w*audit['paired_cost'],axis=1)
            info=screen_policy(c[d],g[d],a,m=3,ec=.03,em=.01,kappa=.5,
                 delta=.05/3,number_policies=len(CONFIG['candidate_methods']))
            decisions[method]=info
            audits.append({'stage':stage,'method':method,**{k:(json.dumps(v) if isinstance(v,list) else v) for k,v in info.items()}})
        joint=robust_risk(p,pc,r@z.T,.03,.01)
        separate=sum(robust_risk(p,pc,r[:,e,None]*z[None,:,e],.03,.01)['upper'] for e in range(j))
        frozen={'stage':stage,'window':window,'model_names':past['model_names'],
            'boundaries':ref['boundaries'],'p':p,'pc':pc,'z':z,'gates':gates,
            'confidence_rule':'highest per-expert margin empirical-CDF rank on windowed past design; ties by fixed expert order',
            'audit_decisions':decisions,'shared_risk':joint['upper'],'separate_risk_same_gate':separate,
            'optimum_bracket':bracket,'frozen_utc':stamp(),'target_matrix_opened':False,
            'reference_ids':ref['reference_ids'],'audit_ids':audit['id'],
            'source_sha256':sha(__file__),'reference_matrix_sha256':sha(MODELS/f'stage_{stage:02d}_reference.npz')}
        frozen_path=OUT/f'stage_{stage:02d}_policy_lock.json';write(frozen_path,frozen)
        # The first opening of this stage's target matrix in this analysis.
        target_opened=stamp();target=load(MODELS/f'stage_{stage:02d}_target.npz')
        target_c=context(target,ref['boundaries']);target_d=disagreement(target)
        stage_predictions={'id':target['id'],'stage':stage,'y':target['y'],
              'context':target_c,'disagreement':target_d,'baseline_error':target['error_baseline']}
        baseline_weights=np.zeros((len(target['id']),j))
        all_rows.append(metrics(target,baseline_weights,'baseline',stage))
        for e,name in enumerate(target['model_names']):
            w=baseline_weights.copy();w[:,e]=1
            all_rows.append(metrics(target,w,'expert_'+str(name),stage))
        for method in CONFIG['candidate_methods']:
            w=confidence_weights(target,ref,activity) if method=='confidence_matched' else gate_weights(target,gates[method],ref['boundaries'])
            accepted=decisions[method]['accepts']
            ws=w if accepted else np.zeros_like(w)
            all_rows.append(metrics(target,w,method,stage))
            all_rows.append(metrics(target,ws,method+'_screened',stage,accepted))
            stage_predictions[method+'_loss']=expected_error(target,w)
            stage_predictions[method+'_screened_loss']=expected_error(target,ws)
            stage_predictions[method+'_coverage']=w.sum(1)
            stage_predictions[method+'_screened_coverage']=ws.sum(1)
            for e,name in enumerate(target['model_names']):stage_predictions[method+'_weight_'+str(name)]=w[:,e]
        for e,name in enumerate(target['model_names']):stage_predictions['expert_'+str(name)+'_loss']=target['error_experts'][:,e]
        pred_rows.append(pd.DataFrame(stage_predictions))
        diagnostics.append({'stage':stage,'joint_risk':joint['upper'],'separate_risk_same_gate':separate,
             'common_adversary_gain':separate-joint['upper'],'risk_primal_dual_gap':joint['gap'],
             'global_optimum_gap':bracket['gap'],'global_exchange_iterations':bracket['iterations'],
             'mixed_contexts':int(np.sum(np.sum(r>1e-7,axis=1)>1)),
             'n_audit_disagreements':int(d.sum()),'n_target_disagreements':int(target_d.sum()),
             'target_opened_utc':target_opened,'policy_lock_sha256':sha(frozen_path),
             'runtime_seconds':time.monotonic()-start})
        checks.append({'stage':stage,'only_design_used_for_routing':bool(np.all(ref['design']['role']=='design')),
             'audit_role_isolated':bool(np.all(audit['role']=='audit')),
             'reference_and_audit_ids_disjoint':len(set(ref['reference_ids'])&set(audit['id']))==0,
             'strictly_past_reference_and_audit':bool(np.all(audit['batch']<stage) and np.all(ref['design']['batch']<stage)),
             'policy_locked_before_target_open':frozen['frozen_utc']<=target_opened,
             'simplex_gates':all(np.min(g)>=-1e-9 and np.max(g.sum(1))<=1+1e-8 for g in gates.values()),
             'matched_context_activity':all(np.allclose(g.sum(1),activity,atol=1e-8) for n,g in gates.items() if n!='development_selected_single'),
             'common_bound_no_larger_than_separate':joint['upper']<=separate+1e-8,
             'optimum_bracket_nonnegative':bracket['gap']>=-1e-7})
        print('frozen and evaluated stage',stage,'seconds',round(time.monotonic()-start,2),flush=True)
    pred=pd.concat(pred_rows,ignore_index=True)
    pred.to_csv(OUT/'row_predictions.csv.gz',index=False,float_format='%.12g')
    stage_metrics=pd.DataFrame(all_rows)
    for method in stage_metrics.method.unique():
        sub=stage_metrics[stage_metrics.method==method]
        key='baseline_error' if method=='baseline' else method+'_loss'
        loss=pred[key].to_numpy();y=pred.y.to_numpy()
        row={'stage':'pooled','method':method,'n':len(pred),'expected_errors':float(loss.sum()),
             'expected_error':float(loss.mean()),'paired_gap':float((loss-pred.baseline_error).mean()),
             'balanced_error':float(np.mean([loss[y==c].mean() for c in np.unique(y)])),
             'overall_expert_coverage':float(np.average(sub.overall_expert_coverage,weights=sub.n)),
             'disagreement_expert_coverage':None,'fraction_mixed_rows':float(np.average(sub.fraction_mixed_rows,weights=sub.n)),
             'audit_accepts':None}
        if method=='baseline':row['disagreement_expert_coverage']=0.
        elif method.startswith('expert_'):row['disagreement_expert_coverage']=1.
        else:row['disagreement_expert_coverage']=float(pred.loc[pred.disagreement,method+'_coverage'].mean())
        all_rows.append(row)
    pd.DataFrame(all_rows).to_csv(OUT/'metrics.csv',index=False,float_format='%.12g')
    pd.DataFrame(audits).to_csv(OUT/'audits.csv',index=False,float_format='%.12g')
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False,float_format='%.12g')
    write(OUT/'validation.json',{'stage_checks':checks,'all_passed':all(all(v for k,v in c.items() if k!='stage') for c in checks),
        'target_total_n':len(pred),'unique_target_ids':pred.id.is_unique,'newly_acquired_labels':0,
        'reference_window_selected_on_development_only':True,'runner_sha256':sha(__file__),
        'scope':'Expected randomized loss; iid audit sensitivity, not natural-future certification'})
    print(pd.DataFrame(all_rows).query("stage=='pooled'")[['method','expected_error','paired_gap']].to_string(index=False))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['development','targets','all'],default='all')
    args=parser.parse_args()
    if args.phase in ['development','all']:develop()
    if args.phase in ['targets','all']:evaluate()


if __name__=='__main__':main()
