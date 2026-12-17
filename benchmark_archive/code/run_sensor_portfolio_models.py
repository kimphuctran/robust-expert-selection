"""Frozen small-pool sensor experts and chronological prediction matrices.

python code/run_sensor_portfolio_models.py --phase development
python code/run_sensor_portfolio_models.py --phase targets

The target replay is exploratory because the public batches were examined in
earlier work. All candidate choices are committed before this execution.
Development selection uses only permanent DESIGN-role outcomes, never AUDIT.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.datasets import load_svmlight_file
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from gas_benchmark import fit_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sensor_portfolio_models"
MODEL_NAMES = ["cumulative_rbf", "rolling2_rbf", "rolling4_rbf", "cumulative_linear", "cumulative_trees"]
CLASSES = np.arange(1, 7)
CONFIG = {
    "status": "exploratory chronological replay on a previously examined public dataset",
    "seed": 2026112708,
    "development_batches": [4, 5, 6, 7],
    "target_batches": [8, 9, 10],
    "baseline": "StandardScaler plus balanced RBF SVC, C=10, gamma=scale; full batches1-3 only",
    "candidate_names": MODEL_NAMES,
    "cumulative_history": "all full initial batches1-3, then only permanent fit60% of every completed batch4+",
    "rolling_history": "only the latest 2 or 4 completed batches; full initial batches1-3 when in-window, permanent fit60% for batch4+; no automatic historical anchor",
    "rbf_parameters": {"C": 10.0, "gamma": "scale", "class_weight": "balanced", "decision_function_shape": "ovr"},
    "linear_parameters": {"C": 1.0, "class_weight": "balanced", "dual": "auto", "max_iter": 10000, "tol": 0.0001},
    "tree_parameters": {"n_estimators": 200, "max_features": "sqrt", "min_samples_leaf": 2, "class_weight": "balanced", "n_jobs": 1},
    "role_assignment": "permutation seeded by seed+batch; floor(.6*n) fit, floor(.2*n) design, remainder audit; permanent for all stages and models",
    "reference_export": "every past design/audit record from batches4 through t-1; batch identifiers permit a predeclared window restriction",
    "single_expert_selection": "minimize the equally weighted mean of prequential DESIGN-role error in batches4-7 among the five fixed experts; ties use declared model order",
    "single_expert_selection_frozen": "after development batch7, before any new target8-10 prediction; selected model family is retained for all three target stages",
    "audit_protection": "No permanent audit-role label is used for expert fitting, hyperparameters, model-family selection, score normalization or context design",
    "score_normalization": "raw model margins plus empirical percentile relative to current past DESIGN margins; percentiles are uncalibrated ranks, not probabilities",
    "outcome_use": "target outcomes enter reported metrics and paired-cost matrices only after candidate fitting and reference prediction locks",
    "newly_acquired_labels": 0,
    "portfolio_handoff": {"context_rule": "three baseline-margin terciles on union disagreement, determined from design records",
                          "context_radius": 0.03, "mechanism_radius": 0.01,
                          "main_minimum_disagreement_coverage": 0.5,
                          "routing": "owned by a separate shared-adversary solver; no portfolio result is implied by this model-preparation script"},
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def id_hash(ids):
    return hashlib.sha256("\n".join(str(v) for v in ids).encode()).hexdigest()


def model_outputs(model, X):
    pred = model.predict(X).astype(int)
    probabilistic = isinstance(model, ExtraTreesClassifier)
    raw = np.asarray(model.predict_proba(X) if probabilistic else model.decision_function(X))
    if raw.ndim == 1:
        raw = np.column_stack([-raw, raw])
    ordered = np.sort(raw, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    score = np.full((len(X), len(CLASSES)), 0.0 if probabilistic else -1e9)
    for j, cls in enumerate(model.classes_):
        score[:, int(cls)-1] = raw[:, j]
    return pred, margin, score


def percentile(reference, values):
    if len(reference) == 0:
        return np.full(len(values), np.nan)
    ref = np.sort(reference)
    return (np.searchsorted(ref, values, side="left") + np.searchsorted(ref, values, side="right")) / (2 * len(ref))


def prediction_bundle(data, models, baseline, reference=None):
    X, y, ids, batches, roles = data
    if len(y) == 0:
        pb, mb, sb = np.empty(0, int), np.empty(0), np.empty((0, 6))
        pe, me, se = np.empty((0, 5), int), np.empty((0, 5)), np.empty((0, 5, 6))
    else:
        pb, mb, sb = model_outputs(baseline, X)
        ee = [model_outputs(models[name], X) for name in MODEL_NAMES]
        pe = np.column_stack([a[0] for a in ee])
        me = np.column_stack([a[1] for a in ee])
        se = np.stack([a[2] for a in ee], axis=1)
    eb = (pb != y).astype(np.int8)
    ee = (pe != y[:, None]).astype(np.int8)
    bundle = {"id": ids, "batch": batches, "role": roles, "y": y,
              "model_names": np.asarray(MODEL_NAMES), "classes": CLASSES,
              "prediction_baseline": pb, "margin_baseline": mb, "score_baseline": sb,
              "prediction_experts": pe, "margin_experts": me, "score_experts": se,
              "error_baseline": eb, "error_experts": ee, "paired_cost": ee-eb[:, None]}
    ref = bundle if reference is None else reference
    keep = ref["role"] == "design"
    bundle["margin_percentile_baseline"] = percentile(ref["margin_baseline"][keep], mb)
    bundle["margin_percentile_experts"] = np.column_stack([
        percentile(ref["margin_experts"][keep, j], me[:, j]) for j in range(5)])
    return bundle


def record_metrics(bundle, stage, phase, split):
    rows = []
    masks = {split: np.ones(len(bundle["y"]), bool)}
    if split == "development":
        masks.update({f"development_{role}": bundle["role"] == role for role in ["fit", "design", "audit"]})
    elif split == "reference":
        masks.update({role: bundle["role"] == role for role in ["design", "audit"]})
    for label, mask in masks.items():
        if not np.any(mask):
            continue
        y = bundle["y"][mask]
        baseline = bundle["error_baseline"][mask]
        losses = np.column_stack([baseline, bundle["error_experts"][mask]])
        for j, name in enumerate(["baseline"] + MODEL_NAMES):
            err = losses[:, j]
            rows.append({"stage": stage, "phase": phase, "split": label, "model": name,
                         "n": len(y), "error": float(err.mean()),
                         "balanced_error": float(np.mean([err[y == c].mean() for c in np.unique(y)])),
                         "paired_gap": float((err-baseline).mean()),
                         "n_classes_present": len(np.unique(y))})
    return rows


def overlap_rows(bundle, stage, split):
    if len(bundle["y"]) == 0:
        return []
    rows = []
    pred = np.column_stack([bundle["prediction_baseline"], bundle["prediction_experts"]])
    loss = np.column_stack([bundle["error_baseline"], bundle["error_experts"]])
    names = ["baseline"] + MODEL_NAMES
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a, b = loss[:, i], loss[:, j]
            rows.append({"stage": stage, "split": split, "model_i": names[i], "model_j": names[j],
                "n": len(a), "prediction_agreement": float(np.mean(pred[:, i] == pred[:, j])),
                "both_wrong": float(np.mean((a == 1) & (b == 1))),
                "i_correct_j_wrong": float(np.mean((a == 0) & (b == 1))),
                "i_wrong_j_correct": float(np.mean((a == 1) & (b == 0))),
                "error_correlation": float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else None})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["development", "targets", "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/benchmarks/gas_sensor_drift_uci224/Dataset")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        if old["configuration"] != CONFIG or old["script_sha256"] != digest(__file__):
            raise ValueError("Existing protocol differs; preserve it and use a separately identified study")
    else:
        write_json(protocol_path, {"configuration": CONFIG, "created_utc": datetime.now(timezone.utc).isoformat(),
            "script_sha256": digest(__file__), "data_sha256": {f"batch{b}.dat": digest(args.data_dir/f"batch{b}.dat") for b in range(1, 11)},
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}})
    start = time.perf_counter()
    cache, split_indices = {}, {}

    def load_batch(b):
        if b not in cache:
            x, y = load_svmlight_file(str(args.data_dir / f"batch{b}.dat"), n_features=128)
            ids = np.array([f"b{b:02d}_{j:05d}" for j in range(len(y))])
            if b <= 3:
                roles = np.full(len(y), "initial_fit", dtype="U12")
                split_indices[b] = {"fit": np.arange(len(y)), "design": np.empty(0, int), "audit": np.empty(0, int)}
            else:
                perm = np.random.default_rng(CONFIG["seed"]+b).permutation(len(y))
                nf, nd = int(.6*len(y)), int(.2*len(y))
                split_indices[b] = {"fit": np.sort(perm[:nf]), "design": np.sort(perm[nf:nf+nd]), "audit": np.sort(perm[nf+nd:])}
                roles = np.empty(len(y), dtype="U12")
                for role, ii in split_indices[b].items(): roles[ii] = role
            cache[b] = (x.toarray(), y.astype(int), ids, np.full(len(y), b), roles)
        return cache[b]

    def concatenate(batches, roles=None):
        chunks = []
        for b in batches:
            data = load_batch(b)
            keep = np.ones(len(data[1]), bool) if roles is None else np.isin(data[4], roles)
            chunks.append(tuple(a[keep] for a in data))
        if not chunks:
            return (np.empty((0, 128)), np.empty(0, int), np.empty(0, dtype="U12"), np.empty(0, int), np.empty(0, dtype="U12"))
        return tuple(np.concatenate([c[j] for c in chunks]) for j in range(5))

    initial = concatenate([1, 2, 3])
    baseline = fit_model(initial[0], initial[1], np.arange(len(initial[1])))
    if args.phase == "targets":
        if not (OUT / "selected_single_expert.json").exists():
            raise ValueError("Run development first to lock the single-expert comparator")
        for b in [4, 5, 6, 7]: load_batch(b)
    stages = ([4, 5, 6, 7] if args.phase == "development" else [8, 9, 10] if args.phase == "targets" else list(range(4, 11)))
    rows, overlaps, support, checks, target_bundles = [], [], [], [], []
    for stage in stages:
        phase = "development" if stage <= 7 else "target"
        stage_start = time.perf_counter()
        if stage == 8 and not (OUT / "selected_single_expert.json").exists():
            raise ValueError("Development selector must be saved before target fitting/evaluation")
        models, train_ids, train_meta = {}, {}, []
        for name in MODEL_NAMES:
            window = 2 if name == "rolling2_rbf" else 4 if name == "rolling4_rbf" else stage-1
            bs = list(range(max(1, stage-window), stage))
            tr = concatenate(bs, roles=["initial_fit", "fit"])
            if name.endswith("rbf"):
                model = fit_model(tr[0], tr[1], np.arange(len(tr[1])))
            elif name == "cumulative_linear":
                model = make_pipeline(StandardScaler(), LinearSVC(**CONFIG["linear_parameters"], random_state=CONFIG["seed"]))
                model.fit(tr[0], tr[1])
            else:
                model = ExtraTreesClassifier(**CONFIG["tree_parameters"], random_state=CONFIG["seed"])
                model.fit(tr[0], tr[1])
            models[name], train_ids[name] = model, tr[2]
            counts = {str(int(b)): int(np.count_nonzero(tr[3] == b)) for b in np.unique(tr[3])}
            meta = {"stage": stage, "model": name, "n_fit": len(tr[1]), "batch_counts": counts,
                    "classes_present": [int(c) for c in model.classes_], "training_ids_sha256": id_hash(tr[2])}
            train_meta.append(meta)
            for b, n in counts.items(): support.append({"stage": stage, "phase": phase, "model": name, "source_batch": int(b), "n_fit": n})
        reference = concatenate(list(range(4, stage)), roles=["design", "audit"])
        ref = prediction_bundle(reference, models, baseline)
        np.savez_compressed(OUT / f"stage_{stage:02d}_reference.npz", **ref)
        np.savez_compressed(OUT / f"stage_{stage:02d}_training_ids.npz", baseline=initial[2], **train_ids)
        audit_ids = set(reference[2][reference[4] == "audit"])
        design_ids = set(reference[2][reference[4] == "design"])
        all_fit = set(initial[2]).union(*(set(x) for x in train_ids.values()))
        lock = {"stage": stage, "phase": phase, "created_utc": datetime.now(timezone.utc).isoformat(),
                "protocol_sha256": digest(protocol_path), "models": train_meta,
                "n_past_design": len(design_ids), "n_past_audit": len(audit_ids),
                "n_unique_fitting_labels": len(all_fit),
                "n_unique_historical_labels": len(all_fit | design_ids | audit_ids),
                "audit_ids_sha256": id_hash(sorted(audit_ids)), "design_ids_sha256": id_hash(sorted(design_ids)),
                "reference_sha256": digest(OUT / f"stage_{stage:02d}_reference.npz"),
                "training_ids_sha256": digest(OUT / f"stage_{stage:02d}_training_ids.npz"),
                "next_batch_not_parsed": stage not in cache,
                "single_expert_selector_sha256": digest(OUT / "selected_single_expert.json") if stage >= 8 else None}
        if not lock["next_batch_not_parsed"] or audit_ids & all_fit or design_ids & all_fit or audit_ids & design_ids:
            raise AssertionError("Chronological role isolation failed")
        write_json(OUT / f"stage_{stage:02d}_model_lock.json", lock)
        # The current batch is parsed only after every model/reference lock.
        current = load_batch(stage)
        bundle = prediction_bundle(current, models, baseline, reference=ref)
        np.savez_compressed(OUT / f"stage_{stage:02d}_{'development' if stage <= 7 else 'target'}.npz", **bundle)
        rows.extend(record_metrics(ref, stage, phase, "reference"))
        rows.extend(record_metrics(bundle, stage, phase, "development" if stage <= 7 else "target"))
        overlaps.extend(overlap_rows(bundle, stage, "development" if stage <= 7 else "target"))
        checks.append({"stage": stage, "phase": phase,
            "candidate_locked_before_current_batch_parsed": lock["next_batch_not_parsed"],
            "audit_excluded_from_all_fit": not bool(audit_ids & all_fit),
            "design_excluded_from_all_fit": not bool(design_ids & all_fit),
            "audit_design_disjoint": not bool(audit_ids & design_ids),
            "all_model_training_batches_strictly_past": all(max(int(b) for b in m["batch_counts"]) < stage for m in train_meta),
            "all_prediction_ids_unique": len(set(bundle["id"])) == len(bundle["id"]),
            "paired_cost_recomputes": bool(np.array_equal(bundle["paired_cost"], (bundle["prediction_experts"] != bundle["y"][:, None]).astype(int) - (bundle["prediction_baseline"] != bundle["y"])[:, None].astype(int))),
            "finite_raw_margins": bool(np.isfinite(bundle["margin_experts"]).all() and np.isfinite(bundle["margin_baseline"]).all()),
            "elapsed_seconds": time.perf_counter()-stage_start})
        if stage >= 8: target_bundles.append(bundle)
        pd.DataFrame(rows).to_csv(OUT / f"{args.phase}_metrics.csv", index=False)
        pd.DataFrame(support).to_csv(OUT / f"{args.phase}_training_support.csv", index=False)
        pd.DataFrame(overlaps).to_csv(OUT / f"{args.phase}_pairwise_overlap.csv", index=False)
        write_json(OUT / f"{args.phase}_validation.json", {"checks": checks, "runtime_seconds": time.perf_counter()-start,
            "all_checks_pass": all(all(v for k,v in c.items() if k not in ["stage","phase","elapsed_seconds"]) for c in checks),
            "script_sha256": digest(__file__), "protocol_sha256": digest(protocol_path)})
        # Only DESIGN-role development outcomes enter the fixed comparator.
        if stage == 7:
            df = pd.DataFrame(rows)
            select = df[(df.split == "development_design") & df.model.isin(MODEL_NAMES)]
            scores = []
            for name in MODEL_NAMES:
                sr = select[select.model == name]
                if sorted(sr.stage.tolist()) != [4, 5, 6, 7]:
                    raise AssertionError("Incomplete chronological development design evaluation")
                scores.append({"model": name, "mean_batch_design_error": float(sr.error.mean()),
                    "pooled_design_error": float(np.average(sr.error, weights=sr.n)),
                    "mean_batch_design_balanced_error": float(sr.balanced_error.mean()),
                    "n_design_records": int(sr.n.sum())})
            chosen = min(scores, key=lambda s: (s["mean_batch_design_error"], MODEL_NAMES.index(s["model"])))
            pd.DataFrame(scores).to_csv(OUT / "development_model_selection_scores.csv", index=False)
            write_json(OUT / "selected_single_expert.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                "selected_model": chosen["model"], "criterion": CONFIG["single_expert_selection"],
                "selected_score": chosen["mean_batch_design_error"], "score_rows": scores,
                "uses_audit_role_outcomes": False, "uses_target8_10_outcomes": False,
                "all_five_experts_retained_for_portfolio": True,
                "protocol_sha256": digest(protocol_path),
                "development_prediction_sha256": {str(t): digest(OUT/f"stage_{t:02d}_development.npz") for t in range(4,8)}})
        print(f"stage {stage} completed ({phase}), n={len(bundle['y'])}, "
              f"elapsed={time.perf_counter()-stage_start:.2f}s", flush=True)
        del models
        gc.collect()

    if target_bundles:
        y = np.concatenate([d["y"] for d in target_bundles])
        eb = np.concatenate([d["error_baseline"] for d in target_bundles])
        ee = np.concatenate([d["error_experts"] for d in target_bundles])
        pooled = []
        for j, name in enumerate(["baseline"] + MODEL_NAMES):
            err = eb if j == 0 else ee[:, j-1]
            pooled.append({"scope": "pooled batches8-10", "model": name, "n": len(y),
                "error": float(err.mean()), "balanced_error": float(np.mean([err[y==c].mean() for c in np.unique(y)])),
                "paired_gap": float((err-eb).mean())})
        pd.DataFrame(pooled).to_csv(OUT / "target_pooled_metrics.csv", index=False)
        print(pd.DataFrame(pooled).to_string(index=False), flush=True)
    write_json(OUT / "prediction_schema.json", {
        "expert_order": MODEL_NAMES, "baseline": "fixed initial batches1-3, same original SVC",
        "matrices": {"prediction_experts": "n by 5 integer class labels", "margin_experts": "n by 5 native top-two-score differences",
                     "score_experts": "n by 5 by 6, class order1..6; SVC/linear decision scores or ExtraTrees probabilities",
                     "paired_cost": "n by 5, expert zero-one error minus baseline zero-one error",
                     "margin_percentile_experts": "n by 5, uncalibrated design-margin empirical CDF ranks; NaN if no prior design cohort exists"},
        "roles": "fit/design/audit remain permanent for batch4+; target NPZ includes the permanent role the record may take in a later completed-batch update",
        "reference_files": "stage_XX_reference.npz includes every past DESIGN/AUDIT record4..XX-1",
        "target_files": "stage_08_target.npz, stage_09_target.npz, stage_10_target.npz; only open outcomes after portfolio decisions are frozen",
        "baseline_arrays": ["prediction_baseline", "margin_baseline", "score_baseline", "margin_percentile_baseline", "error_baseline"],
        "common_arrays": ["id", "batch", "role", "y", "model_names", "classes"],
        "absent_training_classes": "Raw decision scores for a missing class are -1e9; probability scores are zero. Margins use only classes fitted by the model.",
        "scope": CONFIG["status"], "newly_acquired_labels": 0})


if __name__ == "__main__":
    main()
