#!/usr/bin/env python3
"""Compare predeclared joint-score and componentwise environment calibration.

The saved catalogue, seeds and multinomial draws are those of the main
calibration experiment. Exact binomial regions are unchanged. The additional
calibration fixes eta_C=eta_M=eta/2 before seeing any calibration outcomes.
"""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
from scipy.special import rel_entr

from calibrated_environments import (
    OUT, SEED, REPETITIONS, K, ETA, DELTA, SCALES,
    SAMPLE_SIZES, AMPLITUDES, BITS, OTHER, P_CONDITIONAL, thresholds,
)
from exact_binomial_regions import intervals, exact_upper_divergences


def batch_upper_divergences(counts, n, batch_size=128):
    """The same clipped-simplex maxima as exact_upper_divergences, batched."""
    counts = np.asarray(counts)
    lo, hi = intervals(counts, n, DELTA / (2 * K * counts.shape[1]))
    qlo, qhi = intervals(counts[:, :4].sum(axis=1), n, DELTA / (2 * K))
    a_lo = rel_entr(qlo, .5) + rel_entr(1 - qlo, .5)
    a_hi = rel_entr(qhi, .5) + rel_entr(1 - qhi, .5)
    context = np.maximum(a_lo, a_hi)
    mechanism = np.full(len(counts), -np.inf)
    n_vertices = np.zeros(len(counts), dtype=np.int64)
    residual = 0.
    for start in range(0, len(counts), batch_size):
        stop = min(start + batch_size, len(counts))
        local_lo, local_hi = lo[start:stop], hi[start:stop]
        local_max = np.full(stop - start, -np.inf)
        for i, ids in enumerate(OTHER):
            endpoints = np.where(BITS[None], local_hi[:, None, ids], local_lo[:, None, ids])
            free = 1 - endpoints.sum(axis=2)
            feasible = (free >= local_lo[:, i, None] - 2e-14) & (free <= local_hi[:, i, None] + 2e-14)
            vertices = np.empty((stop - start, len(BITS), counts.shape[1]))
            vertices[:, :, ids] = endpoints
            vertices[:, :, i] = np.maximum(0, free)
            # Only feasible vertices are evaluated. This avoids assigning a
            # meaning to invalid endpoint completions outside the simplex.
            owner, candidate = np.nonzero(feasible)
            valid = vertices[owner, candidate]
            residual = max(residual, float(np.max(np.abs(valid.sum(axis=1) - 1), initial=0)))
            shaped = valid.reshape(-1, 2, 4)
            q = shaped.sum(axis=2)
            values = rel_entr(shaped, q[:, :, None] * P_CONDITIONAL).sum(axis=(1, 2))
            np.maximum.at(local_max, owner, values)
            n_vertices[start:stop] += feasible.sum(axis=1)
        mechanism[start:stop] = local_max
    if not np.all(np.isfinite(mechanism)) or not np.all(n_vertices > 0) or residual >= 1e-12:
        raise ArithmeticError('Vertex calculation failed feasibility or completeness checks.')
    return np.column_stack((context, mechanism)) + 1e-10, n_vertices, residual


def dominance(values, tolerance=1e-12):
    scaled = values / SCALES
    diff = scaled[..., 0] - scaled[..., 1]
    return {
        'context_fraction': float(np.mean(diff > tolerance)),
        'mechanism_fraction': float(np.mean(diff < -tolerance)),
        'tie_fraction': float(np.mean(np.abs(diff) <= tolerance)),
    }


def calibration_rows(upper, true_d, amplitude, n, mode):
    common_order = int(np.ceil((K + 1) * (1 - ETA)))
    separate_order = int(np.ceil((K + 1) * (1 - ETA / 2)))
    rows = []
    for repetition, values in enumerate(upper):
        component = values / SCALES
        scores = component.max(axis=1)
        pivot = np.argsort(scores, kind='stable')[common_order - 1]
        multiplier = float(scores[pivot])
        ray = SCALES * multiplier
        separate = np.partition(values, separate_order - 1, axis=0)[separate_order - 1]
        if np.isclose(component[pivot, 0], component[pivot, 1], atol=1e-12, rtol=0):
            binding = 'tie'
        else:
            binding = 'context' if component[pivot, 0] > component[pivot, 1] else 'mechanism'
        for rule, radii in [('common_ray', ray), ('separate', separate)]:
            joint_th, marginal_th = thresholds(float(radii[0]))
            inclusion = float(np.mean(np.all(true_d <= radii[None] + 1e-12, axis=1)))
            rows.append({
                'amplitude': amplitude, 'sample_size': n, 'mode': mode,
                'repetition': repetition, 'rule': rule,
                'context_radius': float(radii[0]), 'mechanism_radius': float(radii[1]),
                'inclusion': inclusion, 'joint_threshold': float(joint_th),
                'marginal_threshold': float(marginal_th),
                'joint_advantage': int(radii[1] < joint_th),
                'marginal_advantage': int(radii[1] < marginal_th),
                'ray_quantile_component': binding,
                'context_score_fraction': float(np.mean(component[:, 0] > component[:, 1] + 1e-12)),
                'mechanism_score_fraction': float(np.mean(component[:, 1] > component[:, 0] + 1e-12)),
                'tie_score_fraction': float(np.mean(np.abs(component[:, 0] - component[:, 1]) <= 1e-12)),
            })
    return rows


def main():
    all_rows = []
    summaries = []
    catalogues = []
    upper_records = np.empty((len(AMPLITUDES), len(SAMPLE_SIZES), REPETITIONS, K, 2))
    counts_records = np.empty((len(AMPLITUDES), len(SAMPLE_SIZES), REPETITIONS, K, 8), dtype=np.int64)
    ids_records = np.empty((len(AMPLITUDES), REPETITIONS, K), dtype=np.int64)
    largest_residual = 0.
    largest_single_check = 0.
    for ai, amplitude in enumerate(AMPLITUDES):
        saved = np.load(OUT / f'environment_catalogue_{ai}.npz')
        laws, true_d, parameters = saved['laws'], saved['divergences'], saved['parameters']
        ids = np.array([
            np.random.default_rng(np.random.SeedSequence([SEED, ai, r, 0])).integers(0, len(laws), size=K)
            for r in range(REPETITIONS)
        ])
        ids_records[ai] = ids
        max_a, max_b = true_d.max(axis=0)
        midpoint = np.isclose(parameters[:, 0], .5, atol=1e-12)
        catalogues.append({
            'amplitude': amplitude, 'size': len(laws),
            'maximum_context_divergence': float(max_a),
            'maximum_mechanism_divergence': float(max_b),
            'maximum_scaled_context': float(max_a / SCALES[0]),
            'maximum_scaled_mechanism': float(max_b / SCALES[1]),
            'dominance_over_population': dominance(true_d),
            'midpoint_context_example': {
                'q1': .5,
                'maximum_mechanism_divergence_at_q1_half': float(true_d[midpoint, 1].max()),
                'maximum_context_divergence_at_q1_half': float(true_d[midpoint, 0].max()),
            },
        })
        for ni, n in enumerate([0] + SAMPLE_SIZES):
            if n == 0:
                upper = true_d[ids]
                mode = 'exact'
                nv = np.zeros((REPETITIONS, K), dtype=np.int64)
            else:
                counts = np.array([
                    np.array([rng.multinomial(n, laws[index]) for index in ids[r]])
                    for r in range(REPETITIONS)
                    for rng in [np.random.default_rng(np.random.SeedSequence([SEED, ai, r, ni]))]
                ])
                flat_counts = counts.reshape(-1, 8)
                bounds, nverts, residual = batch_upper_divergences(flat_counts, n)
                largest_residual = max(largest_residual, residual)
                for idx in np.linspace(0, len(flat_counts) - 1, 7, dtype=int):
                    expected, vcount = exact_upper_divergences(flat_counts[idx], n)
                    largest_single_check = max(largest_single_check, float(np.max(np.abs(expected - bounds[idx]))))
                    if vcount != nverts[idx] or np.max(np.abs(expected - bounds[idx])) >= 1e-12:
                        raise ArithmeticError('Batched confidence calculation differs from the original routine.')
                upper = bounds.reshape(REPETITIONS, K, 2)
                nv = nverts.reshape(REPETITIONS, K)
                upper_records[ai, ni - 1] = upper
                counts_records[ai, ni - 1] = counts
                mode = 'binomial'
            rows = calibration_rows(upper, true_d, amplitude, n, mode)
            all_rows.extend(rows)
            coverage_event = np.all(upper >= true_d[ids] - 1e-12, axis=(1, 2))
            for rule in ['common_ray', 'separate']:
                block = [r for r in rows if r['rule'] == rule]
                inclusion = np.array([r['inclusion'] for r in block])
                summary = {
                    'amplitude': amplitude, 'sample_size': n, 'mode': mode, 'rule': rule,
                    'repetitions': REPETITIONS,
                    'median_context_radius': float(np.median([r['context_radius'] for r in block])),
                    'median_mechanism_radius': float(np.median([r['mechanism_radius'] for r in block])),
                    'mean_inclusion': float(inclusion.mean()),
                    'minimum_inclusion': float(inclusion.min()),
                    'inclusion_mc_se': float(inclusion.std(ddof=1) / np.sqrt(REPETITIONS)),
                    'joint_advantage_fraction': float(np.mean([r['joint_advantage'] for r in block])),
                    'marginal_advantage_fraction': float(np.mean([r['marginal_advantage'] for r in block])),
                    'component_dominance': dominance(upper),
                    'ray_quantile_context_fraction': float(np.mean([r['ray_quantile_component'] == 'context' for r in block])),
                    'ray_quantile_mechanism_fraction': float(np.mean([r['ray_quantile_component'] == 'mechanism' for r in block])),
                    'ray_quantile_tie_fraction': float(np.mean([r['ray_quantile_component'] == 'tie' for r in block])),
                    'simultaneous_upper_failure_count': int(np.sum(~coverage_event)),
                    'maximum_vertices': int(nv.max()),
                    'median_vertices': float(np.median(nv)),
                }
                summaries.append(summary)
                print({k: summary[k] for k in ['amplitude', 'sample_size', 'rule', 'median_context_radius', 'median_mechanism_radius', 'mean_inclusion', 'joint_advantage_fraction', 'ray_quantile_context_fraction']}, flush=True)
    original_rows = {}
    for name in ['calibration_repetitions.csv', 'binomial_calibration_repetitions.csv']:
        with (OUT / name).open() as stream:
            for row in csv.DictReader(stream):
                n = int(row['sample_size'])
                if name == 'calibration_repetitions.csv' and n != 0:
                    continue
                key = (float(row['amplitude']), n, int(row['repetition']))
                original_rows[key] = row
    largest_replay_difference = 0.
    for row in all_rows:
        if row['rule'] != 'common_ray':
            continue
        old = original_rows[(row['amplitude'], row['sample_size'], row['repetition'])]
        for key in ['context_radius', 'mechanism_radius', 'inclusion']:
            largest_replay_difference = max(largest_replay_difference, abs(row[key] - float(old[key])))
        if row['joint_advantage'] != int(old['joint_advantage']):
            raise ArithmeticError('The retained calibration advantage indicator changed.')
    if largest_replay_difference > 1e-12:
        raise ArithmeticError('The retained calibration table was not reproduced.')
    with (OUT / 'calibration_diagnostics_repetitions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)
    np.savez_compressed(
        OUT / 'calibration_diagnostics_samples.npz', counts=counts_records,
        component_upper_bounds=upper_records, catalogue_ids=ids_records,
        amplitudes=np.array(AMPLITUDES), sample_sizes=np.array(SAMPLE_SIZES),
    )
    result = {
        'protocol': {
            'seed': SEED, 'repetitions': REPETITIONS, 'calibration_environments': K,
            'eta': ETA, 'delta': DELTA, 'scales': SCALES.tolist(),
            'common_order': int(np.ceil((K + 1) * (1 - ETA))),
            'separate_component_error': ETA / 2,
            'separate_order': int(np.ceil((K + 1) * (1 - ETA / 2))),
            'confidence_region': 'Unchanged simultaneous two-sided Clopper-Pearson regions from the primary study.',
            'rule_selection': 'Both rules are fixed comparisons; no post-selection rule is claimed.',
            'candidate_vertex_bound': 8 * 2**7,
            'theoretical_environment_coverage_exact': 1 - ETA,
            'theoretical_environment_coverage_sampled': 1 - ETA - DELTA,
            'same_draws_as_primary': True,
            'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        'catalogues': catalogues, 'summaries': summaries,
        'validation': {
            'maximum_vertex_sum_residual': largest_residual,
            'maximum_discrepancy_against_original_upper_routine': largest_single_check,
            'maximum_primary_table_replay_difference': largest_replay_difference,
        },
    }
    (OUT / 'calibration_diagnostics.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['catalogues'], indent=2))
    print(json.dumps(result['validation'], indent=2))


if __name__ == '__main__':
    main()
