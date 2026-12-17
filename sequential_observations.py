#!/usr/bin/env python3
"""Finite-prefix paired sequential decisions in the known-marginal model."""
from pathlib import Path
import csv
import json
import math
import time

import numpy as np
from scipy.special import logsumexp, rel_entr
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
SEED = 2026121702
ERROR = 0.4
RADIUS = 0.05
ALPHAS = np.array([0.1, 0.01, 0.001])
PARAMETERS = np.array([0.05, 0.10, 0.11, 0.125, 0.15])
REPETITIONS = 256
HORIZON = 250000
ROUNDING_MARGIN = 1e-10


def boundary(e=ERROR, radius=RADIUS):
    u = np.exp(-radius)
    return float((u - 2*e)**2 / (4*(1-u)))


def law(a, e=ERROR):
    """The two disagreement cells can be pooled without losing likelihood."""
    return np.array([1-2*e+a, 2*(e-a), a], dtype=float)


def van_der_corput(k):
    result, weight = 0.0, 0.5
    while k:
        result += (k & 1) * weight
        k >>= 1
        weight *= 0.5
    return result


def prefix_size(n):
    return 0 if n == 0 else math.isqrt(n-1) + 1


def setup(horizon=HORIZON):
    astar = boundary()
    indices = np.arange(1, prefix_size(horizon)+1)
    v = np.array([van_der_corput(int(k)) for k in indices])
    alternatives = np.stack([astar*v, astar+(ERROR-astar)*v])
    pstar = law(astar)
    probabilities = np.stack([1-2*ERROR+alternatives,
                              2*(ERROR-alternatives), alternatives], axis=-1)
    increments = np.log(probabilities / pstar)
    return {
        'astar': astar, 'alternatives': alternatives,
        'logweights': -np.log(indices)-np.log(indices+1),
        'increments': increments,
        'maximum_increment': np.maximum(0, increments.max(axis=-1)),
    }


def log_statistics(counts, n, design):
    k = prefix_size(n)
    if k == 0:
        return np.full(2, -np.inf)
    logs = design['increments'][:, :k] @ counts + design['logweights'][:k]
    return logsumexp(logs, axis=1)


def safe_skip(counts, n, threshold, horizon, design):
    """Skip only intervals for which every possible outcome path stays below.

    For d future pairs, every finite-prefix statistic up to n+d is at most
    sum_{k<=K_(n+d)} w_k L_n(b_k) exp(d max_z log(P_bk/P_star)).
    If this bound is strictly below threshold, no omitted intermediate
    stopping time is possible. Counts for that interval may then be sampled
    directly from the multinomial law. A single pair is always permitted.
    """
    log_likelihoods = design['increments'] @ counts + design['logweights']
    safe = 1
    trial = 2
    remaining = horizon-n
    while trial <= min(1024, remaining):
        k = prefix_size(n+trial)
        upper = logsumexp(log_likelihoods[:, :k] +
                          trial*design['maximum_increment'][:, :k], axis=1)
        if np.max(upper) >= threshold - ROUNDING_MARGIN:
            break
        safe = trial
        trial *= 2
    return min(safe, remaining)


def simulate_one(a, rng, design, horizon=HORIZON, supplied_outcomes=None,
                 accelerate=True, alphas=ALPHAS):
    counts = np.zeros(3, dtype=np.int64)
    pending = set(range(len(alphas)))
    thresholds = np.log(1/np.asarray(alphas)) + ROUNDING_MARGIN
    n, evaluations = 0, 0
    records = {}
    p = law(a)
    while pending and n < horizon:
        lowest = min(thresholds[j] for j in pending)
        d = safe_skip(counts, n, lowest, horizon, design) if accelerate else 1
        if supplied_outcomes is None:
            counts += rng.multinomial(d, p)
        else:
            counts += np.bincount(supplied_outcomes[n:n+d], minlength=3)
        n += d
        logs = log_statistics(counts, n, design)
        evaluations += 1
        for j in tuple(pending):
            hit = np.flatnonzero(logs >= thresholds[j])
            if len(hit):
                side = int(hit[0])  # Lower side first in a numerical tie.
                records[j] = {
                    'alpha': float(alphas[j]), 'pairs': n,
                    'decision': 'below' if side == 0 else 'above',
                    'wrong': int((side == 0) != (a < design['astar'])),
                    'censored': False,
                    'count00': int(counts[0]), 'count_disagree': int(counts[1]),
                    'count11': int(counts[2]),
                    'log_statistic_below': float(logs[0]),
                    'log_statistic_above': float(logs[1]),
                }
                pending.remove(j)
    for j in pending:
        records[j] = {
            'alpha': float(alphas[j]), 'pairs': horizon, 'decision': 'unresolved',
            'wrong': None, 'censored': True,
            'count00': int(counts[0]), 'count_disagree': int(counts[1]),
            'count11': int(counts[2]),
            'log_statistic_below': float(log_statistics(counts, n, design)[0]),
            'log_statistic_above': float(log_statistics(counts, n, design)[1]),
        }
    return [records[j] for j in range(len(alphas))], evaluations


def validate_skipping(design):
    """Compare exact stopping indices on identical complete sample paths."""
    records = []
    for index, a in enumerate([0.05, 0.10, 0.11, 0.125, 0.15]):
        for repetition in range(8):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, 99, index, repetition]))
            outcomes = rng.choice(3, size=12000, p=law(a))
            left, _ = simulate_one(a, rng, design, 12000, outcomes, True, [.1, .01])
            right, _ = simulate_one(a, rng, design, 12000, outcomes, False, [.1, .01])
            assert left == right, (a, repetition, left, right)
            records.append({'a': a, 'repetition': repetition,
                            'identical_literal_and_skipped_stops': True})
    return records


def binomial_interval(successes, n):
    return (0.0 if successes == 0 else float(beta.ppf(.025, successes, n-successes+1)),
            1.0 if successes == n else float(beta.ppf(.975, successes+1, n-successes)))


def main():
    OUT.mkdir(exist_ok=True)
    begin = time.perf_counter()
    design = setup()
    validation = validate_skipping(design)
    rows = []
    for index, a in enumerate(PARAMETERS):
        for repetition in range(REPETITIONS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, index, repetition]))
            result, evaluations = simulate_one(float(a), rng, design)
            for record in result:
                rows.append({'a': float(a), 'repetition': repetition,
                             'path_evaluations': evaluations, **record})
        print('Completed parameter', float(a), flush=True)
    summary = []
    for a in PARAMETERS:
        info = float(rel_entr(law(a), law(design['astar'])).sum())
        side = 0 if a < design['astar'] else 1
        drift = design['increments'][side] @ law(a)
        first = int(np.flatnonzero(drift > 0)[0])+1
        first_activation = (first-1)**2+1
        for alpha in ALPHAS:
            group = [r for r in rows if r['a'] == a and r['alpha'] == alpha]
            stops = np.array([r['pairs'] for r in group])
            censored = sum(r['censored'] for r in group)
            errors = sum(r['wrong'] or 0 for r in group)
            ci = binomial_interval(errors, REPETITIONS)
            lower = float((1-2*alpha)*np.log((1-alpha)/alpha)/info)
            summary.append({
                'a': float(a), 'alpha': float(alpha), 'repetitions': REPETITIONS,
                'paired_information': info, 'asymptotic_pairs_per_nat': 1/info,
                'lower_bound': lower, 'censored': censored,
                'restricted_mean_pairs': float(stops.mean()),
                'mean_pairs': None if censored else float(stops.mean()),
                'mean_standard_error': None if censored else float(stops.std(ddof=1)/np.sqrt(REPETITIONS)),
                'median_pairs': float(np.median(stops)), 'max_pairs': int(stops.max()),
                'mean_to_lower_ratio': None if censored else float(stops.mean()/lower),
                'mean_over_log_confidence': None if censored else float(stops.mean()/np.log(1/alpha)),
                'observed_errors': errors, 'error_frequency': errors/REPETITIONS,
                'error_cp95_lower': ci[0], 'error_cp95_upper': ci[1],
                'first_positive_drift_component': first,
                'first_positive_drift_activation': first_activation,
            })
    with (OUT/'sequential_repetitions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (OUT/'sequential_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (OUT/'sequential_validation.json').write_text(json.dumps(validation, indent=2)+'\n')
    protocol = {
        'e': ERROR, 'mechanism_radius': RADIUS, 'a_star': design['astar'],
        'parameters': PARAMETERS.tolist(), 'alphas': ALPHAS.tolist(),
        'repetitions': REPETITIONS, 'horizon_pairs': HORIZON, 'seed': SEED,
        'rng': 'NumPy default_rng with SeedSequence([seed, parameter_index, repetition])',
        'dense_sequence': 'Base-2 van der Corput v_k; b_k^-=a_star v_k; b_k^+=a_star+(e-a_star)v_k',
        'weights': '1/[k(k+1)], not renormalised',
        'prefix': 'ceil(sqrt(n))', 'activation': '(k-1)^2+1',
        'same_path_across_alphas': True,
        'stopping_rule': 'First finite-prefix sum reaching (1/alpha)*exp(1e-10); fixed lower-side tie rule.',
        'skipping': 'Only intervals whose outcome-independent upper bound is below all pending stopping thresholds are skipped; an exact multinomial sample advances their sufficient counts.',
        'censoring': 'Report restricted mean if any run reaches horizon; no censored mean is labelled an expectation estimate.',
        'runtime_seconds': time.perf_counter()-begin,
    }
    (OUT/'sequential_protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
