from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

EPS = 1e-12


def arr(x: Any) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def mm(v: Any) -> np.ndarray:
    v = arr(v).reshape(-1)
    if len(v) == 0:
        return v
    lo, hi = (float(v.min()), float(v.max()))
    if hi - lo < EPS:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo + EPS)


def effort_from(df: pd.DataFrame) -> np.ndarray:
    effort_cols = [c for c in df.columns if re.search('loc|line|ncss|size|length|statement|stmt|countline|count_line', c.lower())]
    if effort_cols:
        effort = df[effort_cols[0]].to_numpy(float)
    else:
        effort = np.sum(np.abs(df.to_numpy(float)), axis=1)
    effort = arr(effort)
    return effort - effort.min() + 1.0


def scale_for_clustering(X: np.ndarray, scale: int=0) -> np.ndarray:
    X = arr(X)
    if not scale:
        return X
    try:
        Xs = StandardScaler().fit_transform(X)
        return np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return X


def choose_rank_feature(Xdf: pd.DataFrame, mode: str='auto_loc') -> Tuple[np.ndarray, str, Dict[str, Any]]:
    names = list(Xdf.columns)
    loc_patterns = ['^loc$', '\\bloc\\b', 'loc_', '_loc', 'line', 'countline', 'count_line', 'ncss', 'size', 'length', 'statement', 'stmt']
    if mode == 'auto_loc':
        for pat in loc_patterns:
            for c in names:
                if re.search(pat, str(c).lower()):
                    v = arr(Xdf[c].to_numpy(float))
                    return (v, c, {'rank_feature_mode': mode, 'rank_feature_selected': c, 'rank_feature_reason': 'matched LOC/line/size-like pattern'})
        v = effort_from(Xdf)
        return (v, 'effort_fallback', {'rank_feature_mode': mode, 'rank_feature_selected': 'effort_fallback', 'rank_feature_reason': 'no explicit LOC-like column found'})
    if mode == 'first':
        c = names[0]
        return (arr(Xdf[c].to_numpy(float)), c, {'rank_feature_mode': mode, 'rank_feature_selected': c, 'rank_feature_reason': 'first feature requested'})
    if mode in names:
        return (arr(Xdf[mode].to_numpy(float)), mode, {'rank_feature_mode': mode, 'rank_feature_selected': mode, 'rank_feature_reason': 'explicit feature requested'})
    raise ValueError(f"Unknown rank feature '{mode}'. Use auto_loc, first, or an exact feature name.")


def asfm_label_clusters(X_original: np.ndarray, cluster_labels: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    X_original = arr(X_original)
    cluster_labels = np.asarray(cluster_labels).reshape(-1)
    unique_clusters = sorted(np.unique(cluster_labels).tolist())
    sfm = X_original.sum(axis=1)
    asfm: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for c in unique_clusters:
        idx = cluster_labels == c
        counts[str(c)] = int(idx.sum())
        if idx.any():
            asfm[str(c)] = float(np.mean(sfm[idx]))
        else:
            asfm[str(c)] = float('-inf')
    pseudo_y = np.zeros(len(cluster_labels), dtype=int)
    if len(unique_clusters) == 1:
        pseudo_y[:] = 0
        defective_clusters: List[Any] = []
    elif len(unique_clusters) == 2:
        c0, c1 = (unique_clusters[0], unique_clusters[1])
        a0, a1 = (asfm[str(c0)], asfm[str(c1)])
        if abs(a0 - a1) <= EPS:
            n0, n1 = (counts[str(c0)], counts[str(c1)])
            defective_cluster = c0 if n0 <= n1 else c1
        else:
            defective_cluster = c0 if a0 > a1 else c1
        pseudo_y[cluster_labels == defective_cluster] = 1
        defective_clusters = [defective_cluster]
    else:
        mean_asfm = float(np.mean([asfm[str(c)] for c in unique_clusters]))
        defective_clusters = [c for c in unique_clusters if asfm[str(c)] > mean_asfm]
        for c in defective_clusters:
            pseudo_y[cluster_labels == c] = 1
    meta = {'sfm_values': sfm.tolist(), 'cluster_asfm': asfm, 'cluster_counts': counts, 'defective_clusters': [str(c) for c in defective_clusters], 'pseudo_defective_count': int(pseudo_y.sum()), 'pseudo_clean_count': int(len(pseudo_y) - pseudo_y.sum()), 'labeling_rule': 'ASFM: higher average sum of feature values is defective'}
    return (pseudo_y, meta)


def ranking_order_from_pseudo_labels(pseudo_y: np.ndarray, rank_feature: np.ndarray, ascending: int=1) -> np.ndarray:
    pseudo_y = np.asarray(pseudo_y, dtype=int).reshape(-1)
    rank_feature = arr(rank_feature).reshape(-1)
    if len(pseudo_y) != len(rank_feature):
        raise ValueError('pseudo_y and rank_feature must have the same length.')
    defect_idx = np.where(pseudo_y == 1)[0]
    clean_idx = np.where(pseudo_y == 0)[0]
    if ascending:
        defect_order = defect_idx[np.argsort(rank_feature[defect_idx], kind='mergesort')]
        clean_order = clean_idx[np.argsort(rank_feature[clean_idx], kind='mergesort')]
    else:
        defect_order = defect_idx[np.argsort(-rank_feature[defect_idx], kind='mergesort')]
        clean_order = clean_idx[np.argsort(-rank_feature[clean_idx], kind='mergesort')]
    return np.concatenate([defect_order, clean_order]).astype(int)


def score_from_ranking(order: np.ndarray, n: int) -> np.ndarray:
    order = np.asarray(order, dtype=int).reshape(-1)
    if len(order) != n:
        raise ValueError(f'Ranking length {len(order)} does not match n={n}.')
    score = np.zeros(n, dtype=float)
    score[order] = np.arange(n, 0, -1, dtype=float)
    return mm(score)


def fit_kmeans(X_cluster: np.ndarray, seed: int, init: str, n_clusters: int=2, n_init: int=20, max_iter: int=300) -> Tuple[np.ndarray, Dict[str, Any]]:
    X_cluster = arr(X_cluster)
    n_clusters = max(1, min(int(n_clusters), len(X_cluster)))
    if n_clusters < 2:
        return (np.zeros(len(X_cluster), dtype=int), {'algorithm': 'KMeans', 'reason': 'n_clusters < 2'})
    model = KMeans(n_clusters=n_clusters, init=init, n_init=n_init, max_iter=max_iter, random_state=seed, algorithm='lloyd')
    labels = model.fit_predict(X_cluster).astype(int)
    meta = {'algorithm': 'KMeans', 'init': init, 'n_clusters': int(n_clusters), 'n_init': int(n_init), 'max_iter': int(max_iter), 'inertia': float(model.inertia_), 'cluster_centers': model.cluster_centers_.tolist()}
    return (labels, meta)


def initialize_medoids_pp(D: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = D.shape[0]
    medoids = [int(rng.integers(0, n))]
    while len(medoids) < k:
        nearest = np.min(D[:, medoids], axis=1)
        probs = nearest ** 2
        probs[medoids] = 0.0
        total = float(probs.sum())
        if total <= EPS:
            remaining = [i for i in range(n) if i not in medoids]
            if not remaining:
                break
            medoids.append(int(rng.choice(remaining)))
        else:
            probs = probs / total
            medoids.append(int(rng.choice(np.arange(n), p=probs)))
    return np.array(medoids, dtype=int)


def fit_kmedoids_pam(X_cluster: np.ndarray, seed: int, n_clusters: int=2, max_iter: int=100, init: str='kmedoids++') -> Tuple[np.ndarray, Dict[str, Any]]:
    X_cluster = arr(X_cluster)
    n = len(X_cluster)
    n_clusters = max(1, min(int(n_clusters), n))
    if n_clusters < 2:
        return (np.zeros(n, dtype=int), {'algorithm': 'KMedoids_PAM', 'reason': 'n_clusters < 2'})
    rng = np.random.default_rng(seed)
    D = pairwise_distances(X_cluster, metric='euclidean')
    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    if init == 'random':
        medoids = rng.choice(np.arange(n), size=n_clusters, replace=False).astype(int)
    else:
        medoids = initialize_medoids_pp(D, n_clusters, rng)
        if len(medoids) < n_clusters:
            remaining = [i for i in range(n) if i not in set(medoids.tolist())]
            needed = n_clusters - len(medoids)
            if remaining:
                extra = rng.choice(remaining, size=min(needed, len(remaining)), replace=False)
                medoids = np.r_[medoids, extra].astype(int)
    medoids = np.unique(medoids).astype(int)
    while len(medoids) < n_clusters:
        candidate = int(rng.integers(0, n))
        if candidate not in medoids:
            medoids = np.r_[medoids, candidate].astype(int)
    labels = np.zeros(n, dtype=int)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        dist_to_medoids = D[:, medoids]
        labels = np.argmin(dist_to_medoids, axis=1).astype(int)
        new_medoids = medoids.copy()
        for c in range(n_clusters):
            members = np.where(labels == c)[0]
            if len(members) == 0:
                non_medoids = [i for i in range(n) if i not in new_medoids]
                if non_medoids:
                    new_medoids[c] = int(rng.choice(non_medoids))
                continue
            intra = D[np.ix_(members, members)]
            costs = intra.sum(axis=1)
            best_member = members[int(np.argmin(costs))]
            new_medoids[c] = int(best_member)
        if np.array_equal(np.sort(new_medoids), np.sort(medoids)):
            medoids = new_medoids
            converged = True
            break
        medoids = new_medoids
    dist_to_medoids = D[:, medoids]
    labels = np.argmin(dist_to_medoids, axis=1).astype(int)
    total_cost = float(np.min(dist_to_medoids, axis=1).sum())
    meta = {'algorithm': 'KMedoids_PAM', 'n_clusters': int(n_clusters), 'max_iter': int(max_iter), 'init': init, 'medoid_indices': medoids.astype(int).tolist(), 'medoid_points': X_cluster[medoids].tolist(), 'total_distance_cost': total_cost, 'n_iter': int(it), 'converged': bool(converged)}
    return (labels, meta)


def clustering_eadp_score(X: np.ndarray | pd.DataFrame, method: str, seed: int=0, n_clusters: int=2, rank_feature: str='auto_loc', rank_ascending: int=1, scale_clustering: int=0, kmeans_n_init: int=20, kmeans_max_iter: int=300, kmedoids_max_iter: int=100, kmedoids_init: str='kmedoids++', feature_names: List[str] | None=None) -> Tuple[np.ndarray, Dict[str, Any]]:
    if isinstance(X, pd.DataFrame) and feature_names is None:
        feature_names = list(X.columns)
    X_original = arr(X)
    if X_original.ndim != 2 or min(X_original.shape) == 0:
        raise ValueError("X must be a nonempty two-dimensional feature matrix.")
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X_original.shape[1])]
    if len(feature_names) != X_original.shape[1]:
        raise ValueError("feature_names must match the number of columns in X.")
    Xdf = pd.DataFrame(X_original, columns=feature_names)
    X_cluster = scale_for_clustering(X_original, scale=scale_clustering)
    if method == 'KMEANS':
        cluster_labels, cluster_meta = fit_kmeans(X_cluster, seed=seed, init='random', n_clusters=n_clusters, n_init=kmeans_n_init, max_iter=kmeans_max_iter)
    elif method == 'KMEANS_PLUS_PLUS':
        cluster_labels, cluster_meta = fit_kmeans(X_cluster, seed=seed, init='k-means++', n_clusters=n_clusters, n_init=kmeans_n_init, max_iter=kmeans_max_iter)
    elif method == 'KMEDOIDS':
        cluster_labels, cluster_meta = fit_kmedoids_pam(X_cluster, seed=seed, n_clusters=n_clusters, max_iter=kmedoids_max_iter, init=kmedoids_init)
    else:
        raise ValueError(f"Unknown method '{method}'. Use KMEANS, KMEANS_PLUS_PLUS, or KMEDOIDS.")
    pseudo_y, asfm_meta = asfm_label_clusters(X_original, cluster_labels)
    rf_vec, rf_name, rank_meta = choose_rank_feature(Xdf, mode=rank_feature)
    order = ranking_order_from_pseudo_labels(pseudo_y=pseudo_y, rank_feature=rf_vec, ascending=rank_ascending)
    score = score_from_ranking(order, len(X_original))
    meta = {'method': method, 'paper_method': 'unsupervised clustering EADP with ASFM labeling', 'feature_names': list(feature_names), 'n_clusters': int(n_clusters), 'scale_for_clustering': int(scale_clustering), 'cluster_labels': cluster_labels.astype(int).tolist(), 'clustering': cluster_meta, 'asfm_labeling': asfm_meta, 'ranking': {**rank_meta, 'rank_ascending': int(rank_ascending), 'final_order_indices': order.astype(int).tolist(), 'paper_ranking_rule': 'predicted defective modules first; within defective and clean groups, modules are sorted in ascending order of the selected feature'}}
    return (score, meta)
