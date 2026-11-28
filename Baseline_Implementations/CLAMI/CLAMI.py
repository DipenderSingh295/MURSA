from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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


def metric_cutoffs(X: np.ndarray, cutoff: str = "median") -> np.ndarray:

    X = arr(X)

    if cutoff == "median":
        return np.median(X, axis=0)

    if cutoff == "mean":
        return np.mean(X, axis=0)

    if cutoff.startswith("q"):
        q = float(cutoff[1:]) / 100.0
        return np.quantile(X, q, axis=0)

    raise ValueError(
        f"Unknown cutoff '{cutoff}'. Use median, mean, or qXX such as q75."
    )


def higher_metric_matrix(X: np.ndarray, cutoffs: np.ndarray) -> np.ndarray:

    X = arr(X)
    cutoffs = arr(cutoffs).reshape(1, -1)

    return (X > cutoffs).astype(int)


def cla_label_from_k(
    K: np.ndarray,
    label_rule: str = "top_half_clusters",
) -> np.ndarray:

    K = arr(K).reshape(-1)
    unique_k = sorted(np.unique(K).tolist(), reverse=True)

    if len(unique_k) == 0:
        return np.zeros(len(K), dtype=int)

    if label_rule == "top_half_clusters":
        n_top = max(1, int(math.ceil(len(unique_k) / 2.0)))
        buggy_k = set(unique_k[:n_top])
        return np.array([1 if k in buggy_k else 0 for k in K], dtype=int)

    if label_rule == "above_median_k":
        threshold = float(np.median(K))
        return (K > threshold).astype(int)

    if label_rule == "above_median_unique_k":
        threshold = float(np.median(unique_k))
        return (K > threshold).astype(int)

    raise ValueError(
        f"Unknown CLA label rule '{label_rule}'. "
        "Use top_half_clusters, above_median_k, or above_median_unique_k."
    )


def cla_pseudo_label(
    X: np.ndarray,
    cutoff: str = "median",
    label_rule: str = "top_half_clusters",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:

    X = arr(X)
    n, m = X.shape

    cutoffs = metric_cutoffs(X, cutoff=cutoff)
    H = higher_metric_matrix(X, cutoffs)
    K = H.sum(axis=1).astype(float)

    pseudo_y = cla_label_from_k(K, label_rule=label_rule)
    score = K / max(m, 1)

    unique_k, counts = np.unique(K, return_counts=True)

    meta = {
        "cutoff": cutoff,
        "label_rule": label_rule,
        "n_modules": int(n),
        "n_metrics": int(m),
        "metric_cutoffs": cutoffs.tolist(),
        "K_values": K.tolist(),
        "K_cluster_counts": {
            str(float(k)): int(c) for k, c in zip(unique_k, counts)
        },
        "pseudo_buggy_count": int(pseudo_y.sum()),
        "pseudo_clean_count": int(len(pseudo_y) - pseudo_y.sum()),
    }

    return mm(score), pseudo_y, cutoffs, H, meta


def violation_matrix(
    X: np.ndarray,
    cutoffs: np.ndarray,
    pseudo_y: np.ndarray,
) -> np.ndarray:

    X = arr(X)
    pseudo_y = np.asarray(pseudo_y, dtype=int).reshape(-1)
    H = higher_metric_matrix(X, cutoffs)

    violation = (
        ((pseudo_y[:, None] == 1) & (H == 0))
        | ((pseudo_y[:, None] == 0) & (H == 1))
    )

    return violation.astype(int)


def metric_violation_scores(
    X: np.ndarray,
    cutoffs: np.ndarray,
    pseudo_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:

    V = violation_matrix(X, cutoffs, pseudo_y)
    C = V.sum(axis=0).astype(float)
    F = max(X.shape[0], 1)
    MVS = C / F

    return MVS, V


def select_metrics_by_mvs(
    MVS: np.ndarray,
    mode: str = "min",
    level: int = 0,
) -> np.ndarray:

    MVS = arr(MVS).reshape(-1)
    distinct = np.unique(np.round(MVS, 12))
    distinct = np.sort(distinct)

    if len(distinct) == 0:
        return np.arange(len(MVS), dtype=int)

    level = max(0, min(int(level), len(distinct) - 1))
    threshold = distinct[level]

    if mode == "min":
        idx = np.where(np.isclose(MVS, threshold, atol=1e-12))[0]

    elif mode == "cumulative":
        idx = np.where(MVS <= threshold + 1e-12)[0]

    else:
        raise ValueError("mode must be 'min' or 'cumulative'.")

    if len(idx) == 0:
        idx = np.array([int(np.argmin(MVS))], dtype=int)

    return idx.astype(int)


def select_violation_free_instances(
    V: np.ndarray,
    selected_metric_idx: np.ndarray,
) -> np.ndarray:

    V = np.asarray(V, dtype=int)
    selected_metric_idx = np.asarray(selected_metric_idx, dtype=int)

    if V.size == 0 or len(selected_metric_idx) == 0:
        return np.array([], dtype=int)

    selected_V = V[:, selected_metric_idx]
    ok = selected_V.sum(axis=1) == 0

    return np.where(ok)[0].astype(int)


def fallback_selected_instances(
    V: np.ndarray,
    selected_metric_idx: np.ndarray,
    pseudo_y: np.ndarray,
    min_per_class: int = 1,
) -> np.ndarray:

    pseudo_y = np.asarray(pseudo_y, dtype=int).reshape(-1)
    selected_metric_idx = np.asarray(selected_metric_idx, dtype=int)

    if len(selected_metric_idx) == 0:
        return np.arange(len(pseudo_y), dtype=int)

    selected_V = V[:, selected_metric_idx]
    row_v = selected_V.sum(axis=1).astype(float)

    chosen: List[int] = []

    for cls in [0, 1]:
        cls_idx = np.where(pseudo_y == cls)[0]

        if len(cls_idx) == 0:
            continue

        order = cls_idx[np.argsort(row_v[cls_idx], kind="mergesort")]
        k = max(min_per_class, int(math.ceil(0.10 * len(cls_idx))))
        chosen.extend(order[: min(k, len(order))].tolist())

    if not chosen:
        return np.arange(len(pseudo_y), dtype=int)

    return np.array(sorted(set(chosen)), dtype=int)


def standardize_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    X_train_s = np.nan_to_num(X_train_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_s = np.nan_to_num(X_test_s, nan=0.0, posinf=0.0, neginf=0.0)

    return X_train_s, X_test_s


def train_logistic_predict_score(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 0,
    C: float = 1.0,
    max_iter: int = 1000,
) -> Tuple[np.ndarray, Dict[str, Any]]:

    X_train = arr(X_train)
    X_test = arr(X_test)
    y_train = np.asarray(y_train, dtype=int).reshape(-1)

    if len(np.unique(y_train)) < 2:
        raise ValueError("Logistic Regression requires both pseudo classes.")

    X_train_s, X_test_s = standardize_train_test(X_train, X_test)

    clf = LogisticRegression(
        C=float(C),
        solver="liblinear",
        penalty="l2",
        max_iter=max_iter,
        random_state=seed,
        class_weight=None,
    )

    clf.fit(X_train_s, y_train)

    if hasattr(clf, "predict_proba") and 1 in clf.classes_:
        class_index = list(clf.classes_).index(1)
        score = clf.predict_proba(X_test_s)[:, class_index]
    else:
        score = clf.predict(X_test_s).astype(float)

    meta = {
        "classifier": "LogisticRegression",
        "C": float(C),
        "solver": "liblinear",
        "max_iter": int(max_iter),
        "classes": [int(c) for c in clf.classes_],
        "n_train": int(len(y_train)),
        "n_features": int(X_train.shape[1]),
    }

    return mm(score), meta


def cla_score(
    X: np.ndarray,
    seed: int = 0,
    cutoff: str = "median",
    label_rule: str = "top_half_clusters",
    feature_names: List[str] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:

    X = arr(X)
    names = list(feature_names) if feature_names is not None else [f"metric_{i}" for i in range(X.shape[1])]

    score, pseudo_y, cutoffs, H, cla_meta = cla_pseudo_label(
        X,
        cutoff=cutoff,
        label_rule=label_rule,
    )

    meta = {
        "method": "CLA",
        "feature_names": names,
        "cla": cla_meta,
    }

    return score, meta


def clami_score(
    X: np.ndarray,
    seed: int = 0,
    cutoff: str = "median",
    label_rule: str = "top_half_clusters",
    metric_selection_mode: str = "cumulative",
    logistic_C: float = 1.0,
    logistic_max_iter: int = 1000,
    use_fallback_instance_selection: int = 1,
    feature_names: List[str] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:

    X = arr(X)
    names = list(feature_names) if feature_names is not None else [f"metric_{i}" for i in range(X.shape[1])]

    cla_risk, pseudo_y, cutoffs, H, cla_meta = cla_pseudo_label(
        X,
        cutoff=cutoff,
        label_rule=label_rule,
    )

    MVS, V = metric_violation_scores(X, cutoffs, pseudo_y)
    distinct_mvs = np.sort(np.unique(np.round(MVS, 12)))

    best_payload: Dict[str, Any] | None = None

    for level in range(len(distinct_mvs)):
        selected_metric_idx = select_metrics_by_mvs(
            MVS,
            mode=metric_selection_mode,
            level=level,
        )

        selected_instance_idx = select_violation_free_instances(V, selected_metric_idx)
        fallback_used = False

        y_train = pseudo_y[selected_instance_idx] if len(selected_instance_idx) else np.array([], dtype=int)

        if len(selected_instance_idx) == 0 or len(np.unique(y_train)) < 2:
            if use_fallback_instance_selection:
                selected_instance_idx_fb = fallback_selected_instances(
                    V,
                    selected_metric_idx,
                    pseudo_y,
                    min_per_class=1,
                )
                y_train_fb = pseudo_y[selected_instance_idx_fb]

                if len(selected_instance_idx_fb) > 0 and len(np.unique(y_train_fb)) >= 2:
                    selected_instance_idx = selected_instance_idx_fb
                    y_train = y_train_fb
                    fallback_used = True

        selected_names = [names[i] for i in selected_metric_idx]

        payload = {
            "level": int(level),
            "mvs_threshold": float(distinct_mvs[level]) if len(distinct_mvs) else None,
            "selected_metric_indices": selected_metric_idx.tolist(),
            "selected_features": selected_names,
            "selected_metric_mvs": MVS[selected_metric_idx].tolist(),
            "selected_instance_indices": selected_instance_idx.tolist(),
            "selected_instance_count": int(len(selected_instance_idx)),
            "selected_pseudo_buggy_count": int(y_train.sum()) if len(y_train) else 0,
            "selected_pseudo_clean_count": int(len(y_train) - y_train.sum()) if len(y_train) else 0,
            "fallback_instance_selection_used": bool(fallback_used),
        }

        if len(selected_instance_idx) > 0 and len(np.unique(y_train)) >= 2:
            best_payload = payload
            break

        if best_payload is None:
            best_payload = payload

    if best_payload is None:
        meta = {
            "method": "CLAMI",
            "fallback": "CLA risk because no metric-selection payload was generated",
            "feature_names": names,
            "cla": cla_meta,
            "mvs": MVS.tolist(),
        }

        return cla_risk, meta

    selected_metric_idx = np.asarray(best_payload["selected_metric_indices"], dtype=int)
    selected_instance_idx = np.asarray(best_payload["selected_instance_indices"], dtype=int)

    if (
        len(selected_metric_idx) == 0
        or len(selected_instance_idx) == 0
        or len(np.unique(pseudo_y[selected_instance_idx])) < 2
    ):
        meta = {
            "method": "CLAMI",
            "fallback": "CLA risk because selected pseudo-training data has one or zero classes",
            "feature_names": names,
            "cla": cla_meta,
            "mvs": MVS.tolist(),
            "distinct_mvs": distinct_mvs.tolist(),
            "selection": best_payload,
        }

        return cla_risk, meta

    X_train = X[selected_instance_idx][:, selected_metric_idx]
    y_train = pseudo_y[selected_instance_idx]
    X_test = X[:, selected_metric_idx]

    try:
        score, clf_meta = train_logistic_predict_score(
            X_train,
            y_train,
            X_test,
            seed=seed,
            C=logistic_C,
            max_iter=logistic_max_iter,
        )

        meta = {
            "method": "CLAMI",
            "feature_names": names,
            "cla": cla_meta,
            "mvs": MVS.tolist(),
            "distinct_mvs": distinct_mvs.tolist(),
            "selection": best_payload,
            "classifier": clf_meta,
        }

        return score, meta

    except Exception as e:
        meta = {
            "method": "CLAMI",
            "fallback": "CLA risk because classifier training failed",
            "classifier_error": repr(e),
            "feature_names": names,
            "cla": cla_meta,
            "mvs": MVS.tolist(),
            "distinct_mvs": distinct_mvs.tolist(),
            "selection": best_payload,
        }

        return cla_risk, meta
