#!/usr/bin/env python3
"""Describe frozen sensor-library behaviour and empirical shift diagnostics.

No model or gate is fitted. The mass-transfer calculation is a retrospective
decomposition of the recorded losses, not a rule selected for deployment.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import rel_entr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def disagreement(data):
    return np.any(data['prediction_experts'] != data['prediction_baseline'][:, None], axis=1)


def contexts(data, boundaries):
    return np.searchsorted(boundaries, data['margin_baseline'], side='right')


def atom_counts(costs, context, use, support):
    lookup = {tuple(row): i for i, row in enumerate(support)}
    counts = np.zeros((3, len(support)), dtype=np.int64)
    for cell, row in zip(context[use], costs[use]):
        counts[cell, lookup[tuple(row)]] += 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive-root', type=Path, default=ROOT / 'benchmark_archive')
    archive = parser.parse_args().archive_root.resolve()
    inputs = []
    table_path = archive / 'results/sensor_portfolio/row_predictions.csv.gz'
    recorded = pd.read_csv(table_path)
    inputs.append(table_path)
    stages = []
    details = []
    all_losses = []
    max_replay_error = 0.
    for stage in [8, 9, 10]:
        lock_path = archive / f'results/sensor_portfolio/stage_{stage:02d}_policy_lock.json'
        source_path = archive / f'results/sensor_portfolio_models/stage_{stage:02d}_reference.npz'
        target_path = archive / f'results/sensor_portfolio_models/stage_{stage:02d}_target.npz'
        inputs.extend([lock_path, source_path, target_path])
        lock = json.loads(lock_path.read_text())
        source, target = load_npz(source_path), load_npz(target_path)
        names = list(lock['model_names'])
        cumulative = names.index('cumulative_rbf')
        rolling_two = names.index('rolling2_rbf')
        boundaries = np.asarray(lock['boundaries'])
        p, pc, support = np.asarray(lock['p']), np.asarray(lock['pc']), np.asarray(lock['z'])
        source_c, target_c = contexts(source, boundaries), contexts(target, boundaries)
        source_disagreement, target_disagreement = disagreement(source), disagreement(target)
        source_use = (
            (source['role'] == 'design')
            & (source['batch'] >= max(4, stage - lock['window']))
            & (source['batch'] < stage)
            & source_disagreement
        )
        source_counts = atom_counts(source['paired_cost'], source_c, source_use, support)
        source_n = source_counts.sum(axis=1)
        reconstructed_p = (source_n + .5) / (source_n.sum() + 1.5)
        reconstructed_pc = (source_counts + 1 / len(support)) / (source_n[:, None] + 1)
        if max(np.max(np.abs(p - reconstructed_p)), np.max(np.abs(pc - reconstructed_pc))) > 1e-12:
            raise ArithmeticError('Frozen source law does not match its recorded construction.')
        target_counts = atom_counts(target['paired_cost'], target_c, target_disagreement, support)
        target_n = target_counts.sum(axis=1)
        q = target_n / target_n.sum()
        conditional = np.divide(target_counts, target_n[:, None], out=np.zeros_like(target_counts, dtype=float), where=target_n[:, None] > 0)
        context_kl = float(rel_entr(q, p).sum())
        mechanism_kl = float(q @ rel_entr(conditional, pc).sum(axis=1))
        gate = np.asarray(lock['gates']['shared_robust'])
        weights = gate[target_c].copy()
        weights[~target_disagreement] = 0
        shared_loss = target['error_baseline'] + (weights * target['paired_cost']).sum(axis=1)
        empirical_gate = np.asarray(lock['gates']['empirical_matched'])
        empirical_weights = empirical_gate[target_c].copy()
        empirical_weights[~target_disagreement] = 0
        empirical_loss = target['error_baseline'] + (empirical_weights * target['paired_cost']).sum(axis=1)
        if np.max(np.abs(empirical_weights.sum(axis=1) - weights.sum(axis=1))) > 1e-10:
            raise ArithmeticError('The retained methods do not have matched activity.')
        transferred_weights = weights.copy()
        transferred_weights[:, cumulative] += transferred_weights[:, rolling_two]
        transferred_weights[:, rolling_two] = 0
        transferred_loss = target['error_baseline'] + (transferred_weights * target['paired_cost']).sum(axis=1)
        if np.max(np.abs(transferred_weights.sum(axis=1) - weights.sum(axis=1))) > 1e-12:
            raise ArithmeticError('Counterfactual transfer changed total activity.')
        only_last_context = weights.copy()
        last = target_c == 2
        only_last_context[last, cumulative] += only_last_context[last, rolling_two]
        only_last_context[last, rolling_two] = 0
        context_transfer_loss = target['error_baseline'] + (only_last_context * target['paired_cost']).sum(axis=1)
        original = recorded[recorded.stage == stage].set_index('id').loc[target['id']]
        comparisons = {
            'shared_robust_loss': shared_loss,
            'empirical_matched_loss': empirical_loss,
            'development_selected_single_loss': target['error_experts'][:, cumulative],
        }
        for column, loss in comparisons.items():
            discrepancy = float(np.max(np.abs(loss - original[column].to_numpy())))
            max_replay_error = max(max_replay_error, discrepancy)
            if discrepancy > 1e-10:
                raise ArithmeticError(f'The original {column} rows changed.')
        contexts_detail = []
        for cell in range(3):
            z_source = source['paired_cost'][source_use & (source_c == cell)]
            z_target = target['paired_cost'][target_disagreement & (target_c == cell)]
            groups = []
            if len(z_source):
                _, ids = np.unique(z_source.T, axis=0, return_inverse=True)
                groups = [[names[j] for j in np.flatnonzero(ids == group)] for group in np.unique(ids)]
            contexts_detail.append({
                'context': cell, 'source_disagreement_records': int(source_n[cell]),
                'target_disagreement_records': int(target_n[cell]),
                'source_identical_empirical_cost_column_groups': groups,
                'source_empirical_mean_contrasts': z_source.mean(axis=0).tolist() if len(z_source) else None,
                'source_smoothed_reference_mean_contrasts': (pc[cell] @ support).tolist(),
                'target_mean_contrasts': z_target.mean(axis=0).tolist() if len(z_target) else None,
                'shared_gate': gate[cell].tolist(),
                'empirical_gate': empirical_gate[cell].tolist(),
                'transfer_error_change_contribution': float((transferred_loss - shared_loss)[target_c == cell].sum() / len(shared_loss)),
            })
        item = {
            'stage': stage, 'n': len(shared_loss),
            'target_disagreement_n': int(target_disagreement.sum()),
            'source_disagreement_n': int(source_n.sum()),
            'context_kl_on_union_disagreements': context_kl,
            'mechanism_kl_on_union_disagreements': mechanism_kl,
            'shared_error': float(shared_loss.mean()),
            'empirical_matched_error': float(empirical_loss.mean()),
            'selected_single_error': float(target['error_experts'][:, cumulative].mean()),
            'retrospective_transferred_error': float(transferred_loss.mean()),
            'retrospective_C2_transferred_error': float(context_transfer_loss.mean()),
            'transferred_error_difference': float((transferred_loss - shared_loss).mean()),
            'shared_target_activity': float(weights.sum(axis=1).mean()),
            'shared_disagreement_activity': float(weights.sum(axis=1)[target_disagreement].mean()),
        }
        stages.append(item)
        details.append({
            **item, 'model_names': names,
            'standalone_target_errors': target['error_experts'].mean(axis=0).tolist(),
            'shared_selection_mass_over_all_target_records': weights.mean(axis=0).tolist(),
            'source_context_probabilities': p.tolist(),
            'target_context_probabilities_on_union_disagreements': q.tolist(),
            'contexts': contexts_detail,
        })
        all_losses.append(np.column_stack((shared_loss, empirical_loss, transferred_loss, context_transfer_loss)))
        print(item, flush=True)
    pooled = np.concatenate(all_losses)
    summary = {
        'n': len(pooled), 'shared_error': float(pooled[:, 0].mean()),
        'empirical_matched_error': float(pooled[:, 1].mean()),
        'retrospective_transferred_error': float(pooled[:, 2].mean()),
        'retrospective_C2_transferred_error': float(pooled[:, 3].mean()),
        'transferred_error_difference': float(np.mean(pooled[:, 2] - pooled[:, 0])),
    }
    result = {
        'purpose': 'Describe frozen policy behaviour, observed shift and retrospective loss contributions.',
        'counterfactual_scope': 'Move all rolling-two-batch RBF selection probability to the cumulative RBF at the same activity. Target outcomes quantify the resulting loss difference; this is a retrospective decomposition, not a deployable policy-selection claim.',
        'contrast_support_atoms': 63,
        'radii': {'context': .03, 'mechanism': .01},
        'stages': details, 'pooled': summary,
        'maximum_row_replay_difference': max_replay_error,
        'inputs': [{'path': str(path.relative_to(archive)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in inputs],
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / 'public_diagnostic_mechanisms.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    with (OUT / 'public_diagnostic_mechanisms.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=stages[0])
        writer.writeheader()
        writer.writerows(stages)
    print(summary)
    print('Maximum row replay difference:', max_replay_error)


if __name__ == '__main__':
    main()
