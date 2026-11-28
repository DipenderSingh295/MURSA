from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


EPS = 1e-12


def arr(x: Any) -> np.ndarray:
    return np.nan_to_num(
        np.asarray(x, dtype=float),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def mm(v: Any) -> np.ndarray:
    v = arr(v).reshape(-1)

    if len(v) == 0:
        return v

    lo, hi = float(v.min()), float(v.max())

    if hi - lo < EPS:
        return np.zeros_like(v)

    return (v - lo) / (hi - lo + EPS)


def make_positive_for_log(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X = arr(X)
    X_plus = X + 1.0

    extra_shift = np.zeros(X.shape[1], dtype=float)
    min_vals = np.nanmin(X_plus, axis=0)
    bad = min_vals <= 0.0

    extra_shift[bad] = -min_vals[bad] + EPS

    return X_plus + extra_shift.reshape(1, -1), extra_shift


def derive_thresholds(X: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    X_shifted, extra_shift = make_positive_for_log(X)
    X_log = np.log(X_shifted)

    mu = np.mean(X_log, axis=0)
    sd = np.std(X_log, axis=0, ddof=1) if X_log.shape[0] > 1 else np.zeros(X_log.shape[1])
    thresholds = np.exp(mu + sd)

    meta = {
        "log_add_constant": 1.0,
        "extra_shift_for_log_safety": extra_shift.tolist(),
        "threshold_log_mean": mu.tolist(),
        "threshold_log_sd": sd.tolist(),
        "threshold_shifted_scale": thresholds.tolist(),
    }

    return thresholds, meta


def tcl_pseudo_label(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    X = arr(X)
    n, m = X.shape

    X_shifted, _ = make_positive_for_log(X)
    thresholds, threshold_meta = derive_thresholds(X)

    exceed = X_shifted > thresholds.reshape(1, -1)
    Z = exceed.sum(axis=1).astype(float)

    z_cut = math.floor(float(np.max(Z)) / 2.0) if len(Z) else 0
    pseudo_label = (Z > z_cut).astype(int)
    risk_score = Z / max(m, 1)

    meta = {
        **threshold_meta,
        "n_modules": int(n),
        "n_metrics": int(m),
        "z_cut": float(z_cut),
        "pseudo_faulty_count": int(pseudo_label.sum()),
        "pseudo_nonfaulty_count": int(len(pseudo_label) - pseudo_label.sum()),
    }

    return mm(risk_score), pseudo_label, thresholds, meta


def metric_violation_ratio(
    X: np.ndarray,
    thresholds: np.ndarray,
    pseudo_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    X = arr(X)
    pseudo_y = np.asarray(pseudo_y, dtype=int).reshape(-1)

    X_shifted, _ = make_positive_for_log(X)
    exceed = X_shifted > thresholds.reshape(1, -1)

    violation = (
        ((pseudo_y[:, None] == 1) & (~exceed))
        | ((pseudo_y[:, None] == 0) & exceed)
    )

    mvs = violation.sum(axis=0).astype(float)
    mvr = mvs / max(X.shape[0], 1)

    return mvr, violation.astype(int)


def select_metrics_by_mvr(mvr: np.ndarray, min_count: int) -> np.ndarray:
    mvr = arr(mvr).reshape(-1)
    k = max(1, min(int(min_count), len(mvr)))

    return np.argsort(mvr, kind="mergesort")[:k].astype(int)


def instance_violation_ratio(
    X_selected: np.ndarray,
    thresholds_selected: np.ndarray,
    pseudo_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    X_selected = arr(X_selected)
    pseudo_y = np.asarray(pseudo_y, dtype=int).reshape(-1)

    X_shifted, _ = make_positive_for_log(X_selected)
    exceed = X_shifted > thresholds_selected.reshape(1, -1)

    violation = (
        ((pseudo_y[:, None] == 1) & (~exceed))
        | ((pseudo_y[:, None] == 0) & exceed)
    )

    ivs = violation.sum(axis=1).astype(float)
    ivr = ivs / max(X_selected.shape[1], 1)

    return ivr, violation.astype(int)


def select_instances_by_ivr(
    ivr: np.ndarray,
    pseudo_y: np.ndarray,
    start_frac: float = 0.70,
    min_faulty: int = 2,
) -> Tuple[np.ndarray, float]:
    ivr = arr(ivr).reshape(-1)
    pseudo_y = np.asarray(pseudo_y, dtype=int).reshape(-1)

    order = np.argsort(ivr, kind="mergesort")
    candidate_fracs = sorted(
        set(
            [
                min(max(float(f), 0.0), 1.0)
                for f in [start_frac, 0.80, 0.90, 0.95, 0.99, 1.00]
            ]
        )
    )

    for frac in candidate_fracs:
        k = max(1, int(math.ceil(frac * len(ivr))))
        idx = order[:k]

        if int(pseudo_y[idx].sum()) >= min_faulty and len(np.unique(pseudo_y[idx])) >= 2:
            return idx.astype(int), float(frac)

    return order.astype(int), 1.0


def rose_like_balance(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    noise: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    X = arr(X)
    y = np.asarray(y, dtype=int).reshape(-1)

    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)

    if len(classes) < 2:
        return X, y, {"balanced": False, "reason": "single pseudo-class"}

    max_count = int(counts.max())

    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []

    feature_std = np.std(X, axis=0, ddof=1) if len(X) > 1 else np.zeros(X.shape[1])

    for cls in classes:
        idx = np.where(y == cls)[0]
        need = max_count - len(idx)

        X_cls = X[idx]
        y_cls = y[idx]

        if need > 0:
            sampled = rng.choice(idx, size=need, replace=True)
            X_new = X[sampled].copy()

            if noise > 0:
                X_new = X_new + rng.normal(
                    0.0,
                    noise,
                    size=X_new.shape,
                ) * (feature_std.reshape(1, -1) + EPS)

            X_cls = np.vstack([X_cls, X_new])
            y_cls = np.r_[y_cls, np.full(need, cls, dtype=int)]

        X_parts.append(X_cls)
        y_parts.append(y_cls)

    Xb = np.vstack(X_parts)
    yb = np.concatenate(y_parts)
    perm = rng.permutation(len(yb))

    meta = {
        "balanced": True,
        "classes_before": {str(int(c)): int(v) for c, v in zip(classes, counts)},
        "classes_after": {str(int(c)): int(max_count) for c in classes},
        "rose_noise": float(noise),
    }

    return Xb[perm], yb[perm], meta


def tune_rf_mtry(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_estimators: int = 500,
    cv_folds: int = 10,
    n_jobs: int = 1,
) -> Tuple[int, Dict[str, Any]]:
    X = arr(X)
    y = np.asarray(y, dtype=int).reshape(-1)

    p = X.shape[1]
    classes, counts = np.unique(y, return_counts=True)

    if p <= 1 or len(classes) < 2 or counts.min() < 2:
        return max(1, p), {"tuned": False, "reason": "insufficient classes/features"}

    folds = int(min(cv_folds, counts.min()))

    if folds < 2:
        return max(1, int(round(math.sqrt(p)))), {
            "tuned": False,
            "reason": "insufficient folds",
        }

    candidates = list(range(1, p + 1))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    scores: Dict[str, float] = {}
    best_mtry = candidates[0]
    best_score = -np.inf

    for mtry in candidates:
        try:
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_features=mtry,
                random_state=seed,
                n_jobs=n_jobs,
                class_weight=None,
            )

            vals = cross_val_score(
                clf,
                X,
                y,
                cv=cv,
                scoring="accuracy",
                n_jobs=1,
            )

            score = float(np.mean(vals))

        except Exception:
            score = -np.inf

        scores[str(mtry)] = score

        if score > best_score + EPS:
            best_score = score
            best_mtry = mtry

    return int(best_mtry), {
        "tuned": True,
        "cv_folds": folds,
        "scores": scores,
        "best_accuracy": best_score,
    }


def tcl_score(X: np.ndarray, seed: int = 0) -> Tuple[np.ndarray, Dict[str, Any]]:
    score, pseudo_y, thresholds, meta = tcl_pseudo_label(X)
    meta.update({"method": "TCL"})

    return score, meta


def tclp_score(
    X: np.ndarray,
    seed: int = 0,
    min_metric_rule: str = "ceil_log2",
    instance_start_frac: float = 0.70,
    min_faulty_instances: int = 2,
    rf_trees: int = 500,
    rf_cv_folds: int = 10,
    rf_tune: int = 1,
    rf_n_jobs: int = 1,
    rose_noise: float = 0.0,
    feature_names: List[str] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if feature_names is None and hasattr(X, "columns"):
        feature_names = list(X.columns)

    X = arr(X)
    _, m = X.shape
    names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(m)]

    if len(names) != m:
        raise ValueError("feature_names must match the number of columns in X.")

    tcl_risk, pseudo_y, thresholds, tcl_meta = tcl_pseudo_label(X)
    mvr, _ = metric_violation_ratio(X, thresholds, pseudo_y)

    if min_metric_rule == "ceil_log2":
        min_metrics = max(1, int(math.ceil(math.log2(max(m, 2)))))
    else:
        min_metrics = max(1, int(min_metric_rule))

    selected_metric_idx = select_metrics_by_mvr(mvr, min_metrics)
    X_sel = X[:, selected_metric_idx]
    thresholds_sel = thresholds[selected_metric_idx]
    selected_names = [names[i] for i in selected_metric_idx]

    ivr, _ = instance_violation_ratio(X_sel, thresholds_sel, pseudo_y)
    selected_instance_idx, selected_frac = select_instances_by_ivr(
        ivr,
        pseudo_y,
        start_frac=instance_start_frac,
        min_faulty=min_faulty_instances,
    )

    X_train = X_sel[selected_instance_idx]
    y_train = pseudo_y[selected_instance_idx]

    X_bal, y_bal, balance_meta = rose_like_balance(
        X_train,
        y_train,
        seed=seed,
        noise=rose_noise,
    )

    if len(np.unique(y_bal)) < 2:
        meta = {
            "method": "TCLP",
            "fallback": "TCL risk because refined pseudo-training data has one class",
            "tcl": tcl_meta,
            "n_selected_features": int(len(selected_metric_idx)),
            "selected_features": selected_names,
            "selected_instance_fraction": float(selected_frac),
            "balance": balance_meta,
        }

        return tcl_risk, meta

    if rf_tune:
        best_mtry, tune_meta = tune_rf_mtry(
            X_bal,
            y_bal,
            seed=seed,
            n_estimators=rf_trees,
            cv_folds=rf_cv_folds,
            n_jobs=rf_n_jobs,
        )
    else:
        best_mtry = max(1, int(round(math.sqrt(max(X_bal.shape[1], 1)))))
        tune_meta = {
            "tuned": False,
            "reason": "rf_tune disabled",
            "best_accuracy": None,
        }

    clf = RandomForestClassifier(
        n_estimators=rf_trees,
        max_features=best_mtry,
        random_state=seed,
        n_jobs=rf_n_jobs,
        class_weight=None,
    )
    clf.fit(X_bal, y_bal)

    X_original_selected = X[:, selected_metric_idx]

    if hasattr(clf, "predict_proba") and 1 in clf.classes_:
        class_index = list(clf.classes_).index(1)
        score = clf.predict_proba(X_original_selected)[:, class_index]
    else:
        score = clf.predict(X_original_selected).astype(float)

    meta = {
        "method": "TCLP",
        "tcl": tcl_meta,
        "n_input_features": int(m),
        "n_selected_features": int(len(selected_metric_idx)),
        "min_metric_rule": min_metric_rule,
        "min_metrics_required": int(min_metrics),
        "selected_features": selected_names,
        "selected_instance_fraction": float(selected_frac),
        "selected_pseudo_faulty_count": int(y_train.sum()),
        "selected_pseudo_nonfaulty_count": int(len(y_train) - y_train.sum()),
        "balance": balance_meta,
        "rf": {
            "n_estimators": int(rf_trees),
            "max_features_mtry": int(best_mtry),
            "cv_tuning": tune_meta,
            "classes": [int(c) for c in clf.classes_],
        },
    }

    return mm(score), meta
