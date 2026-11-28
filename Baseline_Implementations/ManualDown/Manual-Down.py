from __future__ import annotations

import re
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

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


def choose_module_size(
    Xdf: pd.DataFrame,
    size_feature: str = "auto",
) -> Tuple[np.ndarray, str, Dict[str, Any]]:
    names = list(Xdf.columns)

    if size_feature != "auto":
        if size_feature not in Xdf.columns:
            raise ValueError(
                f"Requested size feature '{size_feature}' not found. "
                f"Available features include: {names[:20]}"
            )

        size = arr(Xdf[size_feature].to_numpy(float))
        return size - size.min() + 1.0, size_feature, {
            "size_feature_mode": size_feature,
            "size_feature_selected": size_feature,
            "size_feature_reason": "explicit feature requested",
        }

    priority_patterns = [
        r"^sloc$",
        r"\bsloc\b",
        r"source[_-]?lines?[_-]?of[_-]?code",
        r"^loc$",
        r"\bloc\b",
        r"loc_",
        r"_loc",
        r"line[_-]?of[_-]?code",
        r"lines?[_-]?code",
        r"countline",
        r"count_line",
        r"\bline\b",
        r"ncss",
        r"size",
        r"length",
        r"statement",
        r"stmt",
    ]

    for pat in priority_patterns:
        for c in names:
            if re.search(pat, str(c).lower()):
                size = arr(Xdf[c].to_numpy(float))
                size = size - size.min() + 1.0
                return size, c, {
                    "size_feature_mode": "auto",
                    "size_feature_selected": c,
                    "size_feature_reason": f"matched pattern: {pat}",
                }

    size = np.sum(np.abs(Xdf.to_numpy(float)), axis=1)
    size = arr(size)
    size = size - size.min() + 1.0

    return size, "aggregate_effort_fallback", {
        "size_feature_mode": "auto",
        "size_feature_selected": "aggregate_effort_fallback",
        "size_feature_reason": "no SLOC/LOC/line/size-like feature found",
    }


def score_from_order(order: np.ndarray, n: int) -> np.ndarray:
    order = np.asarray(order, dtype=int).reshape(-1)

    if len(order) != n:
        raise ValueError(f"Ranking length {len(order)} does not match n={n}.")

    score = np.zeros(n, dtype=float)
    score[order] = np.arange(n, 0, -1, dtype=float)

    return mm(score)


def manual_down_score(
    X: np.ndarray | pd.DataFrame,
    feature_names: list[str] | None = None,
    size_feature: str = "auto",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if isinstance(X, pd.DataFrame):
        Xdf = X.copy()
        if feature_names is not None:
            Xdf.columns = feature_names
    else:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
            if feature_names is None:
                feature_names = ["loc"]
        if X.ndim != 2 or min(X.shape) == 0:
            raise ValueError("X must contain at least one module and one feature.")
        if feature_names is None:
            feature_names = [f"metric_{i}" for i in range(X.shape[1])]
        Xdf = pd.DataFrame(X, columns=feature_names)

    if Xdf.empty:
        raise ValueError("X must contain at least one module and one feature.")

    size, selected_size_feature, size_meta = choose_module_size(
        Xdf,
        size_feature=size_feature,
    )

    n = len(size)
    order = np.argsort(-size, kind="mergesort")
    score = score_from_order(order, n)

    meta = {
        "method": "MANUALDOWN",
        "paper_method": "simple module size model",
        "description": "larger module size is more defect-prone",
        "feature_names": list(Xdf.columns),
        "size_feature": selected_size_feature,
        "size_feature_metadata": size_meta,
        "module_size_values": size.tolist(),
        "ranking_order_indices": order.astype(int).tolist(),
        "uses_source_project_data": False,
        "uses_target_labels_for_training": False,
    }

    return score, meta
