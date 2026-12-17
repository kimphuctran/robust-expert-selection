#!/usr/bin/env python3
"""Evaluate exact-binomial environment calibration on the declared catalogue."""
from pathlib import Path
import csv,json
import numpy as np
from calibrated_environments import (ROOT, OUT, SEED, REPETITIONS, K, ETA, DELTA,
                                    SCALES, SAMPLE_SIZES, AMPLITUDES, catalogue,
                                    divergences, thresholds)
from exact_binomial_regions import exact_upper_divergences


def main():
    rows=[]; summary=[]
    k=int(np.ceil((K+1)*(1-ETA)))
    for ai,amplitude in enumerate(AMPLITUDES):
        _,laws=catalogue(amplitude)
        true_d=divergences(laws)
        for repetition in range(REPETITIONS):
            env_rng=np.random.default_rng(np.random.SeedSequence([SEED,ai,repetition,0]))
            ids=env_rng.integers(0,len(laws),size=K)
            for mi,n in enumerate(SAMPLE_SIZES,start=1):
                rng=np.random.default_rng(np.random.SeedSequence([SEED,ai,repetition,mi]))
                upper=[];nv=[]
                for i in ids:
                    u,v=exact_upper_divergences(rng.multinomial(n,laws[i]),n)
                    upper.append(u);nv.append(v)
                upper=np.array(upper)
                scores=(upper/SCALES).max(axis=1)
                multiplier=float(np.partition(scores,k-1)[k-1])
                eps_c,eps_m=SCALES*multiplier
                th_full,th_marg=thresholds(eps_c)
                inclusion=float(np.mean(np.all(true_d<=[eps_c+1e-12,eps_m+1e-12],axis=1)))
                rows.append({'amplitude':amplitude,'sample_size':n,'repetition':repetition,
                             'context_radius':float(eps_c),'mechanism_radius':float(eps_m),
                             'inclusion':inclusion,'joint_threshold':float(th_full),
                             'marginal_threshold':float(th_marg),
                             'joint_advantage':int(eps_m<th_full),
                             'marginal_advantage':int(eps_m<th_marg),
                             'upper_scores_cover_calibration':int(np.all(upper>=true_d[ids]-1e-12)),
                             'maximum_vertices':max(nv)})
        for n in SAMPLE_SIZES:
            block=[r for r in rows if r['amplitude']==amplitude and r['sample_size']==n]
            summary.append({'amplitude':amplitude,'sample_size':n,'calibration_environments':K,
                            'repetitions':REPETITIONS,'catalogue_size':len(laws),
                            'confidence_region':'simultaneous exact binomial intervals',
                            'median_context_radius':float(np.median([r['context_radius'] for r in block])),
                            'median_mechanism_radius':float(np.median([r['mechanism_radius'] for r in block])),
                            'mean_inclusion':float(np.mean([r['inclusion'] for r in block])),
                            'minimum_inclusion':float(np.min([r['inclusion'] for r in block])),
                            'inclusion_mc_se':float(np.std([r['inclusion'] for r in block],ddof=1)/np.sqrt(REPETITIONS)),
                            'joint_advantage_frequency':float(np.mean([r['joint_advantage'] for r in block])),
                            'marginal_advantage_frequency':float(np.mean([r['marginal_advantage'] for r in block])),
                            'upper_score_failure_count':sum(1-r['upper_scores_cover_calibration'] for r in block)})
            print(summary[-1],flush=True)
    with (OUT/'binomial_calibration_repetitions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/'binomial_calibration_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'binomial_calibration_protocol.json').write_text(json.dumps({
        'calibration_orders':'calibration_orders.json','sampling_protocol':'calibration_protocol.json',
        'same_calibration_environments_and_multinomial_draws_as_hoeffding':True,
        'delta_for_joint_cells':DELTA/2,'delta_for_context':DELTA/2,
        'per_cell_interval_failure':DELTA/(2*K*8),
        'per_context_interval_failure':DELTA/(2*K),
        'algorithm':'Exact two-sided Clopper-Pearson intervals; maximum mechanism divergence over clipped-simplex vertices; maximum binary context divergence at interval endpoints.'},indent=2)+'\n')

if __name__=='__main__':
    main()
