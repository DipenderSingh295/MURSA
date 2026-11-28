"""MURSA scoring core extracted from the supplied final RQ1–RQ4 runner.
Input: cleaned numeric target-project metrics and predefined view specification.
No ground-truth labels are required or consumed by the scoring functions.
"""
from __future__ import annotations
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import multivariate_normal, norm as _norm, rankdata
from sklearn.neighbors import NearestNeighbors

EPS = 1e-12
VIEW_ORDER = [
    "structural_burden",
    "evolutionary_instability",
    "coordination_complexity",
    "dependency_exposure",
]

VIEW_SHORT = {
    "structural_burden": "SB",
    "evolutionary_instability": "EI",
    "coordination_complexity": "CC",
    "dependency_exposure": "DE",
}


def arr(x: Any) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def empirical_midrank(v: Sequence[float]) -> np.ndarray:
    """u=(midrank-1/2)/n exactly as in the MURSA methodology."""
    x = np.asarray(v, dtype=float).reshape(-1)
    n = len(x)
    if n == 0:
        return np.asarray([], dtype=float)
    r = rankdata(x, method="average")
    return (r - 0.5) / float(n)


def normal_scores(u: Sequence[float]) -> np.ndarray:
    uu = np.asarray(u, dtype=float).reshape(-1)
    return _norm.ppf(np.clip(uu, 1e-12, 1.0 - 1e-12))


def directional_evidence_from_u(u: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == +1:
        return np.maximum(2.0 * u - 1.0, 0.0)
    if orientation == -1:
        return np.maximum(1.0 - 2.0 * u, 0.0)
    if orientation == 0:
        return 2.0 * np.abs(u - 0.5)
    raise ValueError(f"Unsupported orientation {orientation}")


def compute_view_evidence(d: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    X = d["X"]
    out: Dict[str, Dict[str, Any]] = {}
    for view in VIEW_ORDER:
        if view not in d["views"]:
            continue
        meta = d["views"][view]
        g_idx = list(meta["graph_indices"])
        r_idx = list(meta["risk_indices"])
        u_by_idx: Dict[int, np.ndarray] = {}
        for j in g_idx:
            u_by_idx[j] = empirical_midrank(X[:, j])
        evidences = []
        a_by_idx: Dict[int, np.ndarray] = {}
        for j in r_idx:
            a = directional_evidence_from_u(u_by_idx[j], meta["orientations"][j])
            a_by_idx[j] = a
            evidences.append(a)
        if not evidences:
            continue
        r = np.mean(np.column_stack(evidences), axis=1)
        out[view] = {
            "r": np.asarray(r, dtype=float),
            "u_by_idx": u_by_idx,
            "a_by_idx": a_by_idx,
            "graph_indices": g_idx,
            "risk_indices": r_idx,
            "orientations": dict(meta["orientations"]),
        }
    return out


def pooled_directional_score(view_ev: Dict[str, Dict[str, Any]]) -> np.ndarray:
    cols: List[np.ndarray] = []
    for view in VIEW_ORDER:
        if view in view_ev:
            cols.extend(view_ev[view]["a_by_idx"].values())
    if not cols:
        n = len(next(iter(view_ev.values()))["r"]) if view_ev else 0
        return np.zeros(n, dtype=float)
    return np.mean(np.column_stack(cols), axis=1)


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < EPS or np.std(b) < EPS:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(r):
        return 0.0
    return float(np.clip(r, -0.999999, 0.999999))


def bvn_cdf_vector(g1: np.ndarray, g2: np.ndarray, rho: float) -> np.ndarray:
    points = np.column_stack([g1, g2])
    cov = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
    try:
        try:
            vals = multivariate_normal.cdf(
                points, mean=np.zeros(2), cov=cov, allow_singular=True,
                rng=np.random.default_rng(314159265)
            )
        except TypeError:  # SciPy versions before the rng keyword
            vals = multivariate_normal.cdf(points, mean=np.zeros(2), cov=cov, allow_singular=True)
        vals = np.asarray(vals, dtype=float).reshape(-1)
    except Exception:
        vals = np.array(
            [
                multivariate_normal.cdf([x, y], mean=np.zeros(2), cov=cov, allow_singular=True)
                for x, y in points
            ],
            dtype=float,
        )
    return np.clip(vals, 0.0, 1.0)


def couple_views(r_by_view: Dict[str, np.ndarray]) -> Dict[str, Any]:
    keys = [v for v in VIEW_ORDER if v in r_by_view]
    if not keys:
        raise ValueError("No active MURSA risk views.")
    R = np.column_stack([np.asarray(r_by_view[v], dtype=float) for v in keys])
    c = np.mean(R, axis=1)
    n = len(c)
    if len(keys) == 1:
        return {
            "keys": keys,
            "c": c,
            "b": c.copy(),
            "Jbar": np.zeros(n),
            "pairs": {},
            "v_by_view": {keys[0]: empirical_midrank(R[:, 0])},
        }

    v_by_view = {v: empirical_midrank(r_by_view[v]) for v in keys}
    g_by_view = {v: normal_scores(v_by_view[v]) for v in keys}
    pair_info: Dict[Tuple[str, str], Dict[str, Any]] = {}
    J_cols: List[np.ndarray] = []

    for i, m in enumerate(keys):
        for l in keys[i + 1:]:
            rho = safe_corr(g_by_view[m], g_by_view[l])
            vm, vl = v_by_view[m], v_by_view[l]
            gm, gl = g_by_view[m], g_by_view[l]
            phi2 = bvn_cdf_vector(gm, gl, rho)
            pi = 1.0 - _norm.cdf(gm) - _norm.cdf(gl) + phi2
            pm = 1.0 - vm
            pl = 1.0 - vl
            denom = np.minimum(pm, pl)
            ratio = np.clip(pi / np.maximum(denom, EPS), 0.0, 1.0)
            J = np.minimum(r_by_view[m], r_by_view[l]) * np.maximum(1.0 - ratio, 0.0)
            J = np.clip(J, 0.0, 1.0)
            pair_info[(m, l)] = {
                "rho": rho,
                "pi": pi,
                "p_m": pm,
                "p_l": pl,
                "J": J,
            }
            J_cols.append(J)

    Jbar = np.mean(np.column_stack(J_cols), axis=1) if J_cols else np.zeros(n)
    b = c + c * (1.0 - c) * Jbar
    b = np.clip(b, 0.0, 1.0)
    return {
        "keys": keys,
        "c": c,
        "b": b,
        "Jbar": Jbar,
        "pairs": pair_info,
        "v_by_view": v_by_view,
    }


def build_view_transition(
    Z: np.ndarray,
    k: int,
    chunk_size: int = 256,
) -> Tuple[sparse.csr_matrix, Dict[str, Any]]:
    """
    Exact self-tuning affinity with all ties at the k-th boundary retained.
    Distances are evaluated in chunks to avoid allocating a full n x n matrix.
    """
    Z = np.asarray(Z, dtype=float)
    n = Z.shape[0]
    if n == 1:
        return sparse.identity(1, format="csr"), {
            "n": 1, "k": 0, "nnz": 1, "mean_degree": 1.0, "zero_boundary_count": 0
        }

    kk = int(min(max(1, k), n - 1))
    nn = NearestNeighbors(n_neighbors=kk + 1, metric="euclidean")
    nn.fit(Z)
    dist_k, _ = nn.kneighbors(Z)
    boundary = dist_k[:, -1].astype(float)
    sigma = boundary.copy()
    zero_rows = np.where(sigma <= EPS)[0]
    if len(zero_rows):
        for i in zero_rows:
            di = cdist(Z[[i]], Z, metric="euclidean").reshape(-1)
            positive = di[di > EPS]
            sigma[i] = float(np.min(positive)) if len(positive) else 1.0

    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    tol = 1e-12

    for start in range(0, n, max(1, int(chunk_size))):
        end = min(n, start + max(1, int(chunk_size)))
        D = cdist(Z[start:end], Z, metric="euclidean")
        for local_i, i in enumerate(range(start, end)):
            di = D[local_i]
            mask = di <= (boundary[i] + tol * max(1.0, boundary[i]))
            mask[i] = False
            js = np.where(mask)[0]
            if len(js) == 0:
                continue
            den = sigma[i] * sigma[js]
            w = np.exp(-(di[js] ** 2) / np.maximum(den, EPS))
            good = np.isfinite(w) & (w > 0)
            if np.any(good):
                rows.append(np.full(np.sum(good), i, dtype=int))
                cols.append(js[good].astype(int))
                vals.append(w[good].astype(float))

    if rows:
        rr = np.concatenate(rows)
        cc = np.concatenate(cols)
        vv = np.concatenate(vals)
        W = sparse.csr_matrix((vv, (rr, cc)), shape=(n, n), dtype=float)
        W = W.maximum(W.T)
    else:
        W = sparse.csr_matrix((n, n), dtype=float)

    deg = np.asarray(W.sum(axis=1)).reshape(-1)
    empty = np.where(deg <= EPS)[0]
    if len(empty):
        W = W.tolil()
        for i in empty:
            W[i, i] = 1.0
        W = W.tocsr()
        deg = np.asarray(W.sum(axis=1)).reshape(-1)

    P = sparse.diags(1.0 / np.maximum(deg, EPS)) @ W
    P = P.tocsr()
    info = {
        "n": int(n),
        "k": int(kk),
        "nnz": int(W.nnz),
        "mean_degree": float(np.mean(np.diff(W.indptr))),
        "zero_boundary_count": int(len(zero_rows)),
        "fallback_self_loop_count": int(len(empty)),
    }
    return P, info


def construct_multiview_graph(
    d: Dict[str, Any],
    view_ev: Dict[str, Dict[str, Any]],
    k: int,
    chunk_size: int,
) -> Tuple[sparse.csr_matrix, Dict[str, sparse.csr_matrix], Dict[str, Dict[str, Any]]]:
    Ps: Dict[str, sparse.csr_matrix] = {}
    infos: Dict[str, Dict[str, Any]] = {}
    for view in VIEW_ORDER:
        if view not in view_ev:
            continue
        g_idx = view_ev[view]["graph_indices"]
        U = np.column_stack([view_ev[view]["u_by_idx"][j] for j in g_idx])
        Z = _norm.ppf(np.clip(U, 1e-12, 1.0 - 1e-12))
        Pm, info = build_view_transition(Z, k=k, chunk_size=chunk_size)
        Ps[view] = Pm
        infos[view] = info
    keys = [v for v in VIEW_ORDER if v in Ps]
    if not keys:
        raise ValueError("No graph could be constructed for any active view.")
    P = Ps[keys[0]].copy().multiply(0.0)
    for v in keys:
        P = P + Ps[v]
    P = (P * (1.0 / len(keys))).tocsr()
    return P, Ps, infos


def refine_vector(
    base: np.ndarray,
    P: sparse.csr_matrix,
    beta: float,
    tol: float,
    max_iter: int,
) -> Tuple[np.ndarray, int, float]:
    b = np.asarray(base, dtype=float).reshape(-1)
    if beta <= 0:
        return b.copy(), 0, 0.0
    s = b.copy()
    diff = np.inf
    for t in range(1, int(max_iter) + 1):
        s_new = (1.0 - beta) * b + beta * P.dot(s)
        diff = float(np.max(np.abs(s_new - s)))
        s = np.asarray(s_new, dtype=float)
        if diff <= tol:
            return np.clip(s, 0.0, 1.0), t, diff
    return np.clip(s, 0.0, 1.0), int(max_iter), diff


def refine_matrix(
    base: np.ndarray,
    P: sparse.csr_matrix,
    beta: float,
    tol: float,
    max_iter: int,
) -> Tuple[np.ndarray, int, float]:
    B = np.asarray(base, dtype=float)
    if beta <= 0:
        return B.copy(), 0, 0.0
    S = B.copy()
    diff = np.inf
    for t in range(1, int(max_iter) + 1):
        S_new = (1.0 - beta) * B + beta * P.dot(S)
        diff = float(np.max(np.abs(S_new - S)))
        S = np.asarray(S_new, dtype=float)
        if diff <= tol:
            return S, t, diff
    return S, int(max_iter), diff


def local_view_attribution(
    r_by_view: Dict[str, np.ndarray],
    coupling: Dict[str, Any],
) -> Tuple[List[str], np.ndarray]:
    keys = list(coupling["keys"])
    K = len(keys)
    n = len(coupling["c"])
    Phi = np.zeros((n, K), dtype=float)
    if K == 1:
        Phi[:, 0] = r_by_view[keys[0]]
        return keys, Phi

    factor = coupling["c"] * (1.0 - coupling["c"]) / (K * (K - 1))
    for m_idx, m in enumerate(keys):
        pair_sum = np.zeros(n, dtype=float)
        for l in keys:
            if l == m:
                continue
            key = (m, l) if (m, l) in coupling["pairs"] else (l, m)
            pair_sum += coupling["pairs"][key]["J"]
        Phi[:, m_idx] = r_by_view[m] / K + factor * pair_sum
    return keys, Phi


def otsu_threshold_exact(scores: np.ndarray) -> Tuple[float, bool]:
    """Exact discrete Otsu threshold over unique score values."""
    s = np.asarray(scores, dtype=float).reshape(-1)
    uniq, counts = np.unique(s, return_counts=True)
    if len(uniq) <= 1:
        return float(uniq[0]) if len(uniq) else 0.0, True
    weights = counts.astype(float) / counts.sum()
    omega = np.cumsum(weights)
    mu = np.cumsum(weights * uniq)
    mu_t = mu[-1]
    valid = np.arange(len(uniq) - 1)
    den = omega[valid] * (1.0 - omega[valid])
    sigma_b = (mu_t * omega[valid] - mu[valid]) ** 2 / np.maximum(den, EPS)
    idx = int(valid[int(np.nanargmax(sigma_b))])
    tau = 0.5 * (uniq[idx] + uniq[idx + 1])
    return float(tau), False


def binary_decision(s: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    tau, degenerate = otsu_threshold_exact(s)
    if degenerate:
        pred = np.zeros(len(s), dtype=int)
    else:
        pred = (np.asarray(s) >= tau).astype(int)
    return pred, {
        "threshold": float(tau),
        "threshold_degenerate_fallback": int(degenerate),
        "predicted_risk_proportion": float(np.mean(pred)) if len(pred) else np.nan,
    }


def mursa_predict(
    d: Dict[str, Any],
    k: Optional[int] = None,
    beta: float = 0.5,
    tol: float = 1e-10,
    max_iter: int = 1000,
    chunk_size: int = 256,
    precomputed_view_evidence: Optional[Dict[str, Dict[str, Any]]] = None,
    precomputed_graphs: Optional[Tuple[sparse.csr_matrix, Dict[str, sparse.csr_matrix], Dict[str, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    n = len(d["X"])
    k0 = int(math.ceil(math.log(max(n, 2)))) if k is None else int(k)
    k0 = int(min(max(1, k0), max(1, n - 1)))

    t = time.perf_counter()
    view_ev = precomputed_view_evidence if precomputed_view_evidence is not None else compute_view_evidence(d)
    t_view = time.perf_counter() - t
    r_by_view = {v: view_ev[v]["r"] for v in VIEW_ORDER if v in view_ev}
    if not r_by_view:
        raise ValueError("No active view has directional risk evidence.")

    t = time.perf_counter()
    coupling = couple_views(r_by_view)
    t_coupling = time.perf_counter() - t

    t = time.perf_counter()
    if precomputed_graphs is None:
        P, Ps, graph_info = construct_multiview_graph(d, view_ev, k0, chunk_size)
    else:
        P, Ps, graph_info = precomputed_graphs
    t_graph = time.perf_counter() - t

    t = time.perf_counter()
    s, refine_iter, refine_diff = refine_vector(coupling["b"], P, beta, tol, max_iter)
    t_refine = time.perf_counter() - t

    t = time.perf_counter()
    attr_keys, phi = local_view_attribution(r_by_view, coupling)
    phi_ref, attr_iter, attr_diff = refine_matrix(phi, P, beta, tol, max_iter)
    t_attr = time.perf_counter() - t

    t = time.perf_counter()
    pred, threshold_info = binary_decision(s)
    t_decision = time.perf_counter() - t

    attr_sum_error = float(np.max(np.abs(np.sum(phi_ref, axis=1) - s)))
    base_attr_error = float(np.max(np.abs(np.sum(phi, axis=1) - coupling["b"])))

    return {
        "s": s,
        "pred": pred,
        "tau": threshold_info["threshold"],
        "threshold_info": threshold_info,
        "view_evidence": view_ev,
        "r_by_view": r_by_view,
        "coupling": coupling,
        "P": P,
        "P_by_view": Ps,
        "graph_info": graph_info,
        "phi_keys": attr_keys,
        "phi": phi,
        "phi_refined": phi_ref,
        "k": k0,
        "beta": float(beta),
        "refinement_iterations": int(refine_iter),
        "refinement_final_residual": float(refine_diff),
        "attribution_iterations": int(attr_iter),
        "attribution_final_residual": float(attr_diff),
        "base_attribution_max_error": base_attr_error,
        "refined_attribution_max_error": attr_sum_error,
        "timing": {
            "view_evidence_sec": t_view,
            "coupling_sec": t_coupling,
            "graph_sec": t_graph,
            "refinement_sec": t_refine,
            "attribution_sec": t_attr,
            "decision_sec": t_decision,
            "mursa_total_sec": time.perf_counter() - t0,
        },
    }


def predict(X, feature_names, mapping, *, k=None, beta=0.5, tol=1e-10,
            max_iter=1000, chunk_size=256):
    """Score an explicitly mapped, preprocessed matrix without defect labels.

    mapping is a list of dictionaries with metric, view, and orientation keys.
    Use None for graph-only metrics, and -1, 0, or +1 for risk-oriented metrics.
    All feature names must be mapped exactly once. Returns the full score record.
    """
    X = np.asarray(X, dtype=float)
    names = list(feature_names)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] != len(names):
        raise ValueError("Expected a matrix of at least two modules and matching feature names")
    if len(set(names)) != len(names) or not np.isfinite(X).all() or np.any(np.var(X, axis=0) == 0):
        raise ValueError("Use unique feature names and finite, nonconstant, preprocessed metrics")
    if not 0 <= beta < 1 or tol <= 0 or max_iter < 1 or chunk_size < 1:
        raise ValueError("Invalid refinement or graph settings")
    lookup = {r['metric']: r for r in mapping}
    if len(lookup) != len(mapping) or set(lookup) != set(names):
        raise ValueError("Each feature must have exactly one approved mapping")
    views = {v: dict(graph_indices=[], risk_indices=[], orientations={}, metrics=[]) for v in VIEW_ORDER}
    for j, name in enumerate(names):
        row = lookup[name]
        view = row['view']
        orientation = row['orientation']
        if view not in views or orientation not in (None, -1, 0, 1):
            raise ValueError(f"Invalid mapping for {name}")
        meta = views[view]
        meta['graph_indices'].append(j)
        meta['metrics'].append(name)
        if orientation is not None:
            meta['risk_indices'].append(j)
            meta['orientations'][j] = int(orientation)
    views = {v: meta for v, meta in views.items() if meta['risk_indices']}
    if not views:
        raise ValueError("No active directional view")
    return mursa_predict(dict(X=X, names=names, views=views), k=k, beta=beta,
                         tol=tol, max_iter=max_iter, chunk_size=chunk_size)
