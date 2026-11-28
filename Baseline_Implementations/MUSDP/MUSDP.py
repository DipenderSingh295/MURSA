from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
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


def smat_standard(X: Any) -> np.ndarray:
    X = arr(X)
    if len(X) < 2:
        return X
    try:
        return np.nan_to_num(
            StandardScaler().fit_transform(X),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    except Exception:
        return X


VIEW_ALIASES = {
    "C": "code",
    "P": "process",
    "O": "ownership",
    "CODE": "code",
    "PROCESS": "process",
    "OWNERSHIP": "ownership",
}


def parse_view_set(view_set: str) -> List[str]:
    s = view_set.strip()
    if not s:
        raise ValueError("Empty MUSDP view set.")

    if re.search(r"[,;+\s]+", s):
        raw = re.split(r"[,;+\s]+", s)
    elif s.upper() in VIEW_ALIASES:
        raw = [s]
    elif re.fullmatch(r"[CcPpOo]+", s):
        raw = list(s)
    else:
        raw = [s]

    out: List[str] = []

    for token in raw:
        if not token:
            continue
        key = token.upper()
        if key not in VIEW_ALIASES:
            raise ValueError(
                f"Unknown view token '{token}'. Use C, P, O, CP, CO, PO, CPO, or code/process/ownership."
            )
        view = VIEW_ALIASES[key]
        if view not in out:
            out.append(view)

    if not out:
        raise ValueError("Empty MUSDP view set.")

    return out


def musdp_view_groups(names: Sequence[str]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {"code": [], "process": [], "ownership": []}

    ownership_pat = re.compile(
        r"owner|ownership|own[_-]?commit|major[_-]?commit|minor[_-]?commit|"
        r"developer|author|\bdev\b|ndev|nuc|contrib|experience|\bexp\b|"
        r"author[_-]?date|committer",
        flags=re.I,
    )

    process_pat = re.compile(
        r"added[_-]?lines?|add[_-]?lines?|del[_-]?lines?|deleted[_-]?lines?|"
        r"churn|change|changed|revision|revisions|modified|delta|entropy|"
        r"bugfix|fix|age|\bla\b|\bld\b|\blt\b|\bnd\b|\bnf\b|\bns\b",
        flags=re.I,
    )

    for j, name in enumerate(names):
        low = str(name).lower()
        if ownership_pat.search(low):
            groups["ownership"].append(j)
        elif process_pat.search(low):
            groups["process"].append(j)
        else:
            groups["code"].append(j)

    return groups


def _spearman_abs_corr(df: pd.DataFrame) -> pd.DataFrame:
    corr = (
        df.corr(method="spearman")
        .abs()
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    corr_arr = corr.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr_arr, 0.0)
    return pd.DataFrame(corr_arr, index=corr.index, columns=corr.columns)


def autospearman_select(
    X: np.ndarray,
    names: Sequence[str],
    corr_threshold: float = 0.70,
    redundancy_r2_threshold: float = 0.90,
    min_features: int = 1,
) -> Tuple[np.ndarray, List[str], List[int], Dict[str, Any]]:
    X = arr(X)
    names = list(names)

    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("autospearman_select() received an empty feature matrix.")

    df = pd.DataFrame(X, columns=names)
    df = df.loc[:, df.nunique(dropna=True) > 1].copy()

    if df.shape[1] == 0:
        df = pd.DataFrame(X[:, [0]], columns=[names[0]])

    original_names = list(names)
    removed_corr: List[str] = []
    removed_redun: List[str] = []

    while df.shape[1] > max(min_features, 1):
        corr = _spearman_abs_corr(df)
        corr_arr = corr.to_numpy(dtype=float, copy=True)
        max_corr = float(corr_arr.max()) if corr_arr.size else 0.0

        if max_corr <= corr_threshold + EPS:
            break

        pair_idx = np.argwhere(corr_arr >= max_corr - EPS)
        if pair_idx.size == 0:
            break

        i, j = pair_idx[0]
        c1, c2 = corr.columns[int(i)], corr.columns[int(j)]

        mean1 = float(corr[c1].mean())
        mean2 = float(corr[c2].mean())

        if abs(mean1 - mean2) > EPS:
            drop_col = c1 if mean1 > mean2 else c2
        else:
            v1 = float(df[c1].var())
            v2 = float(df[c2].var())
            drop_col = c1 if v1 <= v2 else c2

        df = df.drop(columns=[drop_col])
        removed_corr.append(str(drop_col))

    if df.shape[1] > max(min_features, 1) + 1:
        while df.shape[1] > max(min_features, 1):
            Xs = smat_standard(df.to_numpy(float))
            r2_values: Dict[str, float] = {}

            for col_idx, col in enumerate(df.columns):
                other_idx = [k for k in range(df.shape[1]) if k != col_idx]
                if not other_idx:
                    continue

                try:
                    model = LinearRegression()
                    model.fit(Xs[:, other_idx], Xs[:, col_idx])
                    r2_values[str(col)] = float(model.score(Xs[:, other_idx], Xs[:, col_idx]))
                except Exception:
                    r2_values[str(col)] = 0.0

            if not r2_values:
                break

            worst_col, worst_r2 = max(r2_values.items(), key=lambda kv: kv[1])

            if worst_r2 < redundancy_r2_threshold - EPS:
                break

            if df.shape[1] <= max(min_features, 1):
                break

            df = df.drop(columns=[worst_col])
            removed_redun.append(str(worst_col))

    selected_names = list(df.columns)
    selected_indices = [original_names.index(c) for c in selected_names]

    meta = {
        "n_input_features": len(original_names),
        "n_selected_features": len(selected_names),
        "removed_by_correlation": removed_corr,
        "removed_by_redundancy": removed_redun,
    }

    return df.to_numpy(float), selected_names, selected_indices, meta


def zscore_preprocess(X: np.ndarray) -> np.ndarray:
    return smat_standard(X)


def normalized_laplacian_from_view(Xz: np.ndarray) -> np.ndarray:
    Xz = arr(Xz)

    K = Xz @ Xz.T
    K = np.array(K, dtype=float, copy=True)
    K[K < 0.0] = 0.0
    K = (K + K.T) / 2.0

    deg = K.sum(axis=1)
    inv_sqrt = 1.0 / np.sqrt(deg + EPS)

    L = K * inv_sqrt[:, None] * inv_sqrt[None, :]
    return np.nan_to_num((L + L.T) / 2.0, nan=0.0, posinf=0.0, neginf=0.0)


def orthonormalize(U: np.ndarray) -> np.ndarray:
    U = arr(U)

    if U.ndim != 2:
        U = U.reshape(-1, 1)

    try:
        Q, _ = np.linalg.qr(U)
        return Q[:, : U.shape[1]]
    except Exception:
        return U


def top_eigenvectors(M: np.ndarray, k: int = 2, seed: int = 0) -> np.ndarray:
    M = np.nan_to_num((arr(M) + arr(M).T) / 2.0, nan=0.0, posinf=0.0, neginf=0.0)

    n = M.shape[0]
    k = max(1, min(int(k), n))

    if n > k + 1:
        try:
            from scipy.sparse.linalg import eigsh

            rng = np.random.default_rng(seed)
            vals, vecs = eigsh(
                M,
                k=k,
                which="LA",
                tol=1e-4,
                maxiter=max(300, 10 * n),
                v0=rng.normal(size=n),
            )

            order = np.argsort(vals)[::-1]
            return orthonormalize(np.real(vecs[:, order]))

        except Exception:
            pass

    try:
        vals, vecs = np.linalg.eigh(M)
        order = np.argsort(vals)[::-1][:k]
        return orthonormalize(np.real(vecs[:, order]))

    except Exception:
        rng = np.random.default_rng(seed)
        return orthonormalize(rng.normal(size=(n, k)))


def projectors_distance(U_old: List[np.ndarray], U_new: List[np.ndarray]) -> float:
    total = 0.0
    for a, b in zip(U_old, U_new):
        Pa = a @ a.T
        Pb = b @ b.T
        total += float(np.linalg.norm(Pa - Pb, ord="fro")) / (Pa.size + EPS)
    return total


def coregularized_embeddings(
    Ls: Sequence[np.ndarray],
    n_clusters: int = 2,
    lambda_coreg: float = 0.10,
    max_iter: int = 30,
    tol: float = 1e-7,
    seed: int = 0,
) -> List[np.ndarray]:
    if not Ls:
        raise ValueError("No Laplacian matrices were supplied to MUSDP.")

    k = max(2, int(n_clusters))
    U_list = [top_eigenvectors(L, k=k, seed=seed + i) for i, L in enumerate(Ls)]

    if len(U_list) == 1 or lambda_coreg <= 0:
        return U_list

    for _ in range(max_iter):
        old = [U.copy() for U in U_list]
        projectors = [U @ U.T for U in U_list]
        total_projector = np.sum(projectors, axis=0)

        for v, L in enumerate(Ls):
            consensus = total_projector - projectors[v]
            U_list[v] = top_eigenvectors(
                L + float(lambda_coreg) * consensus,
                k=k,
                seed=seed + 1009 + v,
            )

        if projectors_distance(old, U_list) <= tol:
            break

    return U_list


def row_normalize(U: np.ndarray) -> np.ndarray:
    U = arr(U)
    return U / (np.linalg.norm(U, axis=1, keepdims=True) + EPS)


def kmeans_two_clusters(U: np.ndarray, seed: int = 0) -> np.ndarray:
    Z = row_normalize(U)
    n = len(Z)

    if n < 2:
        return np.zeros(n, dtype=int)

    coord = Z[:, 0]
    i0 = int(np.argmin(coord))
    i1 = int(np.argmax(coord))

    if i0 == i1 or np.allclose(Z[i0], Z[i1]):
        order = np.argsort(coord, kind="mergesort")
        labels = np.zeros(n, dtype=int)
        labels[order[n // 2:]] = 1
        return labels.astype(int)

    centers = np.vstack([Z[i0], Z[i1]]).astype(float)
    labels = np.zeros(n, dtype=int)
    prev = None

    for _ in range(100):
        distances = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(distances, axis=1).astype(int)

        if len(np.unique(labels)) < 2:
            order = np.argsort(coord, kind="mergesort")
            labels = np.zeros(n, dtype=int)
            labels[order[n // 2:]] = 1

        if prev is not None and np.array_equal(labels, prev):
            break

        prev = labels.copy()

        for k in [0, 1]:
            if np.any(labels == k):
                centers[k] = Z[labels == k].mean(axis=0)

    if len(np.unique(labels)) < 2:
        order = np.argsort(coord, kind="mergesort")
        labels = np.zeros(n, dtype=int)
        labels[order[n // 2:]] = 1

    return labels.astype(int)


def label_clusters(labels: np.ndarray, Xz: np.ndarray, scheme: str) -> np.ndarray:
    labels = np.asarray(labels, dtype=int).reshape(-1)
    Xz = arr(Xz)

    uniq = sorted(np.unique(labels).tolist())

    if len(uniq) < 2:
        return np.zeros(len(labels), dtype=float)

    c0, c1 = uniq[:2]
    idx0, idx1 = labels == c0, labels == c1

    row_sums = Xz.sum(axis=1)

    med0 = float(np.median(row_sums[idx0])) if idx0.any() else -np.inf
    med1 = float(np.median(row_sums[idx1])) if idx1.any() else -np.inf

    n0, n1 = int(idx0.sum()), int(idx1.sum())

    if scheme == "MUSDP_v1":
        if abs(med0 - med1) <= EPS:
            defective_cluster = c0 if n0 <= n1 else c1
        else:
            defective_cluster = c0 if med0 > med1 else c1

    elif scheme == "MUSDP_v2":
        if n0 == n1:
            defective_cluster = c0 if med0 >= med1 else c1
        else:
            defective_cluster = c0 if n0 < n1 else c1

    else:
        raise ValueError(f"Unknown MUSDP scheme: {scheme}")

    return (labels == defective_cluster).astype(float)


def make_musdp_views(
    Xdf: pd.DataFrame,
    selected_views: Sequence[str],
    corr_threshold: float,
    redundancy_r2_threshold: float,
    min_view_features: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str], Dict[str, Any]]:
    names = list(Xdf.columns)
    base_groups = musdp_view_groups(names)

    Xz_views: List[np.ndarray] = []
    Ls: List[np.ndarray] = []
    view_names: List[str] = []
    meta: Dict[str, Any] = {}

    for view_name in selected_views:
        idx = base_groups.get(view_name, [])

        if not idx:
            continue

        view_feature_names = [names[i] for i in idx]
        X_view = Xdf.iloc[:, idx].to_numpy(dtype=float, copy=True)

        try:
            X_sel, sel_names, sel_local_idx, as_meta = autospearman_select(
                X_view,
                view_feature_names,
                corr_threshold=corr_threshold,
                redundancy_r2_threshold=redundancy_r2_threshold,
                min_features=min_view_features,
            )
        except Exception as e:
            X_sel = np.array(X_view, dtype=float, copy=True)
            sel_names = view_feature_names
            sel_local_idx = list(range(len(view_feature_names)))
            as_meta = {
                "n_input_features": len(view_feature_names),
                "n_selected_features": len(view_feature_names),
                "removed_by_correlation": [],
                "removed_by_redundancy": [],
                "autospearman_error": repr(e),
            }

        if X_sel.shape[1] == 0:
            continue

        Xz = zscore_preprocess(X_sel)
        L = normalized_laplacian_from_view(Xz)

        Xz_views.append(Xz)
        Ls.append(L)
        view_names.append(view_name)

        meta[view_name] = {
            "original_feature_count": len(view_feature_names),
            "selected_feature_count": len(sel_names),
            "selected_features": sel_names,
            "selected_local_indices": sel_local_idx,
            "autospearman": as_meta,
        }

    if not Ls:
        X_all = Xdf.to_numpy(dtype=float, copy=True)

        X_sel, sel_names, sel_local_idx, as_meta = autospearman_select(
            X_all,
            names,
            corr_threshold=corr_threshold,
            redundancy_r2_threshold=redundancy_r2_threshold,
            min_features=min_view_features,
        )

        Xz = zscore_preprocess(X_sel)

        Xz_views = [Xz]
        Ls = [normalized_laplacian_from_view(Xz)]
        view_names = ["code"]

        meta["code"] = {
            "original_feature_count": len(names),
            "selected_feature_count": len(sel_names),
            "selected_features": sel_names,
            "selected_local_indices": sel_local_idx,
            "autospearman": as_meta,
            "fallback_all_metrics_as_code": True,
        }

    return Xz_views, Ls, view_names, meta


def fallback_continuous_score(Xz_views: Sequence[np.ndarray]) -> np.ndarray:
    if not Xz_views:
        return np.array([])

    parts = [mm(Xz.sum(axis=1)) for Xz in Xz_views if Xz.size]

    if not parts:
        return np.zeros(Xz_views[0].shape[0])

    return mm(np.mean(np.vstack(parts), axis=0))


def musdp_score(
    X: np.ndarray | pd.DataFrame,
    method: str = "MUSDP_v2",
    seed: int = 0,
    view_set: str = "CPO",
    lambda_coreg: float = 0.10,
    coreg_max_iter: int = 30,
    coreg_tol: float = 1e-7,
    corr_threshold: float = 0.70,
    redundancy_r2_threshold: float = 0.90,
    min_view_features: int = 1,
    feature_names: Sequence[str] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if method not in {"MUSDP_v1", "MUSDP_v2"}:
        raise ValueError(f"Unsupported method '{method}'. Use MUSDP_v1 or MUSDP_v2.")

    if isinstance(X, pd.DataFrame) and feature_names is None:
        feature_names = list(X.columns)

    X = arr(X)
    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("X must be a nonempty two-dimensional feature matrix.")

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    else:
        feature_names = list(feature_names)

    if len(feature_names) != X.shape[1]:
        raise ValueError("feature_names must match the number of columns in X.")

    Xdf = pd.DataFrame(X, columns=feature_names)
    selected_views = parse_view_set(view_set)

    Xz_views, Ls, view_names, view_meta = make_musdp_views(
        Xdf=Xdf,
        selected_views=selected_views,
        corr_threshold=corr_threshold,
        redundancy_r2_threshold=redundancy_r2_threshold,
        min_view_features=min_view_features,
    )

    U_list = coregularized_embeddings(
        Ls,
        n_clusters=2,
        lambda_coreg=lambda_coreg,
        max_iter=coreg_max_iter,
        tol=coreg_tol,
        seed=seed,
    )

    view_predictions: List[np.ndarray] = []
    clustering_meta: Dict[str, Any] = {}

    for i, (view_name, U, Xz) in enumerate(zip(view_names, U_list, Xz_views)):
        clusters = kmeans_two_clusters(U, seed=seed + 7919 * (i + 1))
        pred = label_clusters(clusters, Xz, method)
        view_predictions.append(pred)

        clustering_meta[view_name] = {
            "cluster_counts": {
                str(k): int(v)
                for k, v in zip(*np.unique(clusters, return_counts=True))
            },
            "defective_count_by_labeling": int(pred.sum()),
            "nondefective_count_by_labeling": int(len(pred) - pred.sum()),
        }

    if not view_predictions:
        score = fallback_continuous_score(Xz_views)
    else:
        score = np.mean(np.vstack(view_predictions), axis=0)

    if len(score) == 0 or float(np.max(score) - np.min(score)) <= EPS:
        score = fallback_continuous_score(Xz_views)

    if len(score) != len(X):
        raise ValueError(
            f"{method} returned score length {len(score)}, but project has {len(X)} modules."
        )

    meta = {
        "method": method,
        "view_set_requested": view_set,
        "views_used": view_names,
        "lambda_coreg": lambda_coreg,
        "coreg_max_iter": coreg_max_iter,
        "coreg_tol": coreg_tol,
        "corr_threshold": corr_threshold,
        "redundancy_r2_threshold": redundancy_r2_threshold,
        "view_preprocessing": view_meta,
        "clustering": clustering_meta,
    }

    return mm(score).reshape(-1), meta
