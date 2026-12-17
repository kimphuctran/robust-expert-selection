#!/usr/bin/env python3
"""Environment calibration and dependence sensitivity on finite probability models.

The nominal reference, environment catalogue, scales, sample sizes and seeds are
specified here. Calibration environments are iid uniform draws from the catalogue.
Reported inclusion is the exact fraction of the finite catalogue covered by each
calibrated set, averaged over independently repeated calibrations.
"""
from pathlib import Path
from itertools import product
import csv
import json
import hashlib

import numpy as np
from scipy.optimize import brentq, minimize, Bounds, LinearConstraint
from scipy.special import rel_entr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
SEED = 20261217
REPETITIONS = 256
K = 39
ETA = 0.05
DELTA = 0.01
SCALES = np.array([0.05, 0.10])
P_CONTEXT = np.array([0.5, 0.5])
P_CONDITIONAL = np.array([[0.42, 0.28, 0.28, 0.02],
                          [0.36, 0.24, 0.24, 0.16]])
SAMPLE_SIZES = [2000, 20000, 200000]
AMPLITUDES = [0.6, 1.2]
BITS = np.array(list(product([0, 1], repeat=7)), dtype=bool)
OTHER = [np.array([j for j in range(8) if j != i]) for i in range(8)]


def binary_kl(q, p):
    return float(rel_entr(q, p) + rel_entr(1-q, 1-p))


def divergences(h):
    a = np.asarray(h, dtype=float).reshape(-1, 2, 4)
    q = a.sum(axis=2)
    context = rel_entr(q, P_CONTEXT).sum(axis=1)
    mechanism = rel_entr(a, q[:, :, None] * P_CONDITIONAL).sum(axis=(1, 2))
    return np.column_stack((context, mechanism))


def upper_divergences(histogram, n):
    """Maximise both convex divergences over a clipped-simplex confidence region.

    Every vertex fixes at least d-1 coordinates at a box endpoint. Enumerating
    the one free coordinate and the 2**(d-1) endpoint choices therefore includes
    every vertex. Both divergences are convex and continuous on this polytope.
    """
    radius = np.sqrt(np.log(2*K*8/DELTA)/(2*n))
    lo = np.maximum(0, histogram-radius)
    hi = np.minimum(1, histogram+radius)
    vertices = []
    for i, ids in enumerate(OTHER):
        endpoints = np.where(BITS, hi[ids], lo[ids])
        free = 1-endpoints.sum(axis=1)
        feasible = (free >= lo[i]-2e-14) & (free <= hi[i]+2e-14)
        v = np.empty((int(feasible.sum()), 8))
        v[:, ids] = endpoints[feasible]
        v[:, i] = np.maximum(0, free[feasible])
        vertices.append(v)
    vertices = np.concatenate(vertices, axis=0)
    assert len(vertices) > 0
    assert np.max(np.abs(vertices.sum(axis=1)-1)) < 1e-12
    assert np.max(np.maximum(lo-vertices, vertices-hi)) < 1e-12
    values = divergences(vertices)
    # Padding is much larger than the checked double-precision residuals.
    return values.max(axis=0) + 1e-10, len(vertices)


def catalogue(amplitude):
    parameters = []
    laws = []
    g = np.array([-0.5, 0, 0, 0.5])
    h = np.array([0, 1, 1, 0])
    for q1, theta, phi in product(np.linspace(.35, .65, 51),
                                  np.linspace(-amplitude, amplitude, 21),
                                  np.linspace(-.4, .4, 11)):
        q = np.array([q1, 1-q1])
        conditional = P_CONDITIONAL*np.exp(theta*g+phi*h)
        conditional /= conditional.sum(axis=1, keepdims=True)
        laws.append((q[:, None]*conditional).ravel())
        parameters.append((q1, theta, phi))
    return np.array(parameters), np.array(laws)


def neutralisation_cost(e, a):
    return -np.log(2*(e-a)+2*np.sqrt(a*(1-2*e+a)))


def context_minimum(radius):
    if radius >= np.log(2):
        return 0.
    if radius <= 0:
        return .5
    return brentq(lambda q: binary_kl(q,.5)-radius, 0., .5, xtol=1e-14)


def thresholds(radius):
    q = context_minimum(radius)
    full = np.array([neutralisation_cost(.3,.02),neutralisation_cost(.4,.16)])
    marginal = np.array([binary_kl(.5,.3),binary_kl(.5,.4)])
    return q*full[0]+(1-q)*full[1], q*marginal[0]+(1-q)*marginal[1]


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    summary = []
    calibration_orders = []
    k = int(np.ceil((K+1)*(1-ETA)))
    for ai, amplitude in enumerate(AMPLITUDES):
        pars, laws = catalogue(amplitude)
        true_d = divergences(laws)
        true_s = (true_d/SCALES).max(axis=1)
        np.savez_compressed(OUT/f'environment_catalogue_{ai}.npz',parameters=pars,laws=laws,
                            divergences=true_d,scores=true_s)
        for repetition in range(REPETITIONS):
            env_rng = np.random.default_rng(np.random.SeedSequence([SEED,ai,repetition,0]))
            ids = env_rng.integers(0,len(laws),size=K)
            calibration_orders.append({'amplitude':amplitude,'repetition':repetition,
                                       'catalogue_ids':ids.tolist()})
            for mi,n in enumerate([0]+SAMPLE_SIZES):
                if n == 0:
                    scores = true_s[ids]
                    max_vertices = 0
                    upper_event = True
                else:
                    rng = np.random.default_rng(np.random.SeedSequence([SEED,ai,repetition,mi]))
                    uppers=[]
                    vertices=[]
                    for i in ids:
                        counts = rng.multinomial(n,laws[i])
                        upper,vcount = upper_divergences(counts/n,n)
                        uppers.append(upper)
                        vertices.append(vcount)
                    uppers=np.array(uppers)
                    scores=(uppers/SCALES).max(axis=1)
                    max_vertices=max(vertices)
                    upper_event=bool(np.all(uppers >= true_d[ids]-1e-12))
                multiplier=float(np.partition(scores,k-1)[k-1])
                eps_c,eps_m=SCALES*multiplier
                th_full,th_marg=thresholds(eps_c)
                inclusion=float(np.mean(np.all(true_d <= np.array([eps_c,eps_m])+1e-12,axis=1)))
                rows.append({'amplitude':amplitude,'sample_size':n,'repetition':repetition,
                             'context_radius':float(eps_c),'mechanism_radius':float(eps_m),
                             'inclusion':inclusion,'joint_threshold':float(th_full),
                             'marginal_threshold':float(th_marg),
                             'joint_advantage':int(eps_m < th_full),
                             'marginal_advantage':int(eps_m < th_marg),
                             'upper_scores_cover_calibration':int(upper_event),
                             'maximum_vertices':max_vertices})
        for n in [0]+SAMPLE_SIZES:
            block=[r for r in rows if r['amplitude']==amplitude and r['sample_size']==n]
            summary.append({'amplitude':amplitude,'sample_size':n,'calibration_environments':K,
                            'repetitions':REPETITIONS,'catalogue_size':len(laws),
                            'median_context_radius':float(np.median([r['context_radius'] for r in block])),
                            'median_mechanism_radius':float(np.median([r['mechanism_radius'] for r in block])),
                            'mean_inclusion':float(np.mean([r['inclusion'] for r in block])),
                            'minimum_inclusion':float(np.min([r['inclusion'] for r in block])),
                            'inclusion_mc_se':float(np.std([r['inclusion'] for r in block],ddof=1)/np.sqrt(REPETITIONS)),
                            'joint_advantage_frequency':float(np.mean([r['joint_advantage'] for r in block])),
                            'marginal_advantage_frequency':float(np.mean([r['marginal_advantage'] for r in block])),
                            'upper_score_failure_count':sum(1-r['upper_scores_cover_calibration'] for r in block)})
            print(summary[-1],flush=True)
    with (OUT/'calibration_repetitions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (OUT/'calibration_orders.json').write_text(json.dumps(calibration_orders,separators=(',',':'))+'\n')
    (OUT/'calibration_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    config={'seed':SEED,'repetitions':REPETITIONS,'calibration_environments':K,
            'eta':ETA,'delta':DELTA,'scales':SCALES.tolist(),
            'reference_context':P_CONTEXT.tolist(),'reference_conditional':P_CONDITIONAL.tolist(),
            'sample_sizes':SAMPLE_SIZES,'amplitudes':AMPLITUDES,
            'context_grid':[.35,.65,51],'tilt_grid_size':21,'disagreement_tilt_grid':[-.4,.4,11],
            'catalogue_distribution':'uniform','score_order_statistic':k,
            'theoretical_mean_coverage_exact':1-ETA,
            'theoretical_mean_coverage_sampled':1-ETA-DELTA,
            'numerical_padding':1e-10,
            'interpretation':'Averages over random calibration environments and their within-environment samples. Inclusion for each calibration is enumerated over the whole independent target-environment catalogue. Joint-advantage frequencies concern the existence of some contextual route, not full coverage.',
            'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'calibration_protocol.json').write_text(json.dumps(config,indent=2)+'\n')

if __name__=='__main__':
    main()
