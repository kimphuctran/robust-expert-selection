#!/usr/bin/env python3
"""Recompute the main public-data table from frozen predictions and policy locks."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import numpy as np
import pandas as pd
from scipy.special import rel_entr

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive-root',type=Path,required=True,
                        help='Directory containing the retained code/ and results/ folders')
    args=parser.parse_args()
    archive=args.archive_root.resolve()
    sys.path.insert(0,str(archive/'code'))
    from civilcomments_benchmark import solve_exact_robust,rank_rule,apply_rule
    from strict_advantage_threshold import conditional_neutralization,context_threshold
    rows=[];checks=[];inputs=[]
    source=archive/'results/sensor_portfolio/row_predictions.csv.gz'
    data=pd.read_csv(source);inputs.append(source)
    summary_path=archive/'results/sensor_portfolio/report_metrics.csv'
    summary=pd.read_csv(summary_path);inputs.append(summary_path)
    methods={'baseline':'baseline_error',
             'development_selected_single':'development_selected_single_loss',
             'shared_robust':'shared_robust_loss',
             'empirical_matched':'empirical_matched_loss',
             'confidence_matched':'confidence_matched_loss'}
    for method,column in methods.items():
        value=float(data[column].mean())
        reported=float(summary[(summary.stage=='pooled')&(summary.method==method)].iloc[0].expected_error)
        assert abs(value-reported)<1e-10,(method,value,reported)
        rows.append({'dataset':'gas_sensor','method':method,'n':len(data),
                     'expected_error':value,'percentage_error':100*value})
        checks.append({'method':method,'absolute_difference':abs(value-reported)})
    shared=data.shared_robust_coverage.to_numpy()
    for method in ['empirical_matched','confidence_matched']:
        assert np.max(np.abs(shared-data[method+'_coverage']))<1e-10
    gas_cache=archive/'results/gas_predictions.csv.gz'
    gas_lockfile=archive/'results/gas_frozen_designs.json'
    gas_diagnosticfile=archive/'results/gas_radius_diagnostics.csv'
    inputs += [gas_cache,gas_lockfile,gas_diagnosticfile]
    gp=pd.read_csv(gas_cache,usecols=['pair','split','context','delta'])
    gp=gp[(gp.pair=='history3275')&(gp.split=='target')]
    gl=next(d for d in json.loads(gas_lockfile.read_text())['designs']
            if d['pair']=='history3275')
    gas_p=np.asarray(gl['p']);gas_pc=np.asarray(gl['pc'])
    gas_q=np.bincount(gp.context,minlength=len(gas_p))/len(gp)
    gas_conditional=[]
    for c in range(len(gas_p)):
        zc=gp.loc[gp.context==c,'delta'].to_numpy()
        probs=np.array([(zc==v).mean() for v in [-1,0,1]])
        gas_conditional.append(float(rel_entr(probs,gas_pc[c]).sum()))
    gas_context_kl=float(rel_entr(gas_q,gas_p).sum())
    gas_mechanism_kl=float(gas_q@gas_conditional)
    gas_costs,_=conditional_neutralization(gas_pc,np.array([-1.,0.,1.]))
    gas_threshold,_=context_threshold(gas_p,gas_costs,.03)
    gd=pd.read_csv(gas_diagnosticfile)
    gd=gd[(gd.pair=='history3275')&(gd.split=='target_pooled')].iloc[0]
    assert abs(gas_context_kl-gd.empirical_KL_context)<1e-10
    assert abs(gas_mechanism_kl-gd.empirical_KL_mechanism)<1e-10
    cache=archive/'results/civilcomments_predictions_seed17.npz'
    lockfile=archive/'results/civilcomments_gate_lock_seed17.json'
    d=np.load(cache);lock=json.loads(lockfile.read_text());inputs += [cache,lockfile]
    y=d['y'];pb=(d['prob_b']>=.5).astype(int);pe=(d['prob_e']>=.5).astype(int)
    cb=np.maximum(d['prob_b'],1-d['prob_b']);ce=np.maximum(d['prob_e'],1-d['prob_e'])
    context=np.searchsorted(np.array(lock['edges']),ce-cb,side='right')
    disagree=pb!=pe;test=d['test'];td=test&disagree
    q=np.bincount(context[td],minlength=3)/td.sum()
    p=np.array(lock['reference_p']);pc=np.array(lock['reference_pc'])
    r=solve_exact_robust(p,pc,q,.5,.03,.01)
    weights={'Baseline':np.zeros(len(y)),
             'TRIT':r[context]*disagree,
             'Confidence':apply_rule(ce,rank_rule(ce[td],.5))*disagree}
    output_names={'Baseline':'baseline','TRIT':'robust_contextual',
                  'Confidence':'confidence_matched'}
    summaryfile=archive/'results/civilcomments_summary.csv';inputs.append(summaryfile)
    cs=pd.read_csv(summaryfile)
    for method,w in weights.items():
        loss=(pb!=y)+w*((pe!=y).astype(float)-(pb!=y).astype(float))
        value=float(loss[test].mean())
        selected=cs[(cs.seed==17)&(cs.split=='test')&(cs.method==method)]
        if method=='Baseline': selected=selected[selected.protocol=='inductive']
        else: selected=selected[(selected.protocol=='target_budget')&(selected.kappa==.5)]
        recorded=float(selected.iloc[0].error)
        assert abs(value-recorded)<1e-7,(method,value,recorded)
        if method!='Baseline':assert abs(w[td].mean()-.5)<1e-7
        rows.append({'dataset':'civilcomments','method':output_names[method],'n':int(test.sum()),
                     'expected_error':value,'percentage_error':100*value})
        checks.append({'method':output_names[method],'absolute_difference':abs(value-recorded)})
    z=(pe!=y).astype(int)-(pb!=y).astype(int)
    conditional=[]
    for c in range(3):
        sel=td&(context==c)
        probs=np.array([(z[sel]==v).mean() for v in [-1,1]])
        conditional.append(float(rel_entr(probs,pc[c]).sum()))
    costs,_=conditional_neutralization(pc,np.array([-1.,1.]))
    threshold,_=context_threshold(p,costs,.03)
    diagnostics={'initial_gas_pair_context_kl':gas_context_kl,
                 'initial_gas_pair_mechanism_kl':gas_mechanism_kl,
                 'initial_gas_pair_neutralisation_threshold':gas_threshold,
                 'civilcomments_context_kl':float(rel_entr(q,p).sum()),
                 'civilcomments_mechanism_kl':float(q@conditional),
                 'civilcomments_neutralisation_threshold':threshold,
                 'frozen_prediction_checks':checks,
                 'maximum_replay_difference':max(x['absolute_difference'] for x in checks),
                 'inputs':[{'path':str(x.relative_to(archive)),
                            'sha256':hashlib.sha256(x.read_bytes()).hexdigest()} for x in inputs]}
    with (OUT/'public_diagnostics_recomputed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/'public_diagnostics_validation.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    print(json.dumps({'rows':rows,'diagnostics':{k:v for k,v in diagnostics.items() if k!='inputs'}},indent=2))

if __name__=='__main__':
    main()
