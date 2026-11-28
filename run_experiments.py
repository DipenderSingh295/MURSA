#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MURSA_Final_RQ1_RQ4.py

Multi-View Unsupervised Risk Scoring for Software Assessment (MURSA)
===================================================================
Single-click experimental runner aligned with the finalized methodology,
experimental setup, and RQ1-RQ4 evaluation design.

Core guarantees
---------------
1. No target-project defect label is used to construct views, orient metrics,
   estimate risk scores, fit cross-view dependence, construct graphs, refine
   risk, choose the Otsu threshold, or set MURSA parameters.
2. Every retained metric is assigned to exactly one semantic software-risk view.
3. MURSA is deterministic for fixed data and parameters. Randomized stress tests
   use fixed reproducible seeds and never use defect labels to create perturbations.
4. Manuscript performance measures are ROC-AUC and MCC only.
5. Dataset discovery and table-reading conventions are retained from the supplied
   implementation, while all finalized RQ analyses are implemented here.

Implemented research questions
------------------------------
RQ1  Comparative effectiveness. The runner exports MURSA project-level ROC-AUC
     and MCC for combination with the finalized external baseline table.
RQ2  Component validity. Tests directional evidence, semantic views, dependence-
     aware coupling, graph refinement, and matched-size random view partitions.
RQ3  Robustness. Tests k and beta sensitivity, controlled software-risk view
     availability across the four benchmark families, orientation misspecification, Otsu threshold behavior,
     and descriptive runtime/scaling evidence.
RQ4  Attribution validity. Tests leave-one-view-out faithfulness, dominant-view
     behavioral effect, 90% module-subsampling stability, and repository-level
     dominant-view distributions among correctly flagged defective modules.

Install
-------
    pip install numpy pandas scipy scikit-learn openpyxl

Single-click full run
---------------------
    python MURSA_Final_RQ1_RQ4.py --root "Dataset-MURSA" --out "MURSA_Results"

Quick smoke test on one project
-------------------------------
    python MURSA_Final_RQ1_RQ4.py --root "Dataset-MURSA" --out "MURSA_Test" --max_projects 1 --random_partition_draws 2 --orientation_draws 2 --stability_draws 2
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import (
    friedmanchisquare,
    multivariate_normal,
    norm as _norm,
    rankdata,
    spearmanr,
    wilcoxon,
)

from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.neighbors import NearestNeighbors


from MURSA import (VIEW_ORDER, VIEW_SHORT, arr, empirical_midrank, normal_scores, directional_evidence_from_u, compute_view_evidence, pooled_directional_score, safe_corr, bvn_cdf_vector, couple_views, build_view_transition, construct_multiview_graph, refine_vector, refine_matrix, local_view_attribution, otsu_threshold_exact, binary_decision, mursa_predict)
EPS = 1e-12


# -----------------------------------------------------------------------------
# 1. Dataset configuration -- same discovery/label conventions as supplied code
# -----------------------------------------------------------------------------
LABELS = {
    "aeeem": "bugs",
    "github": "contains_bug",
    "githubpython": "contains_bug",
    "jira": "RealBug",
    "kamei": "bug",
    "promise": "bug",
    "relink": "isDefective",
}

EXTS = {".csv", ".txt", ".data", ".dat", ".arff", ".xlsx", ".xls"}


# -----------------------------------------------------------------------------
# 2. General utilities
# -----------------------------------------------------------------------------
def setup_logger(out: Path) -> None:
    (out / "logs").mkdir(parents=True, exist_ok=True)
    for h in list(logging.root.handlers):
        logging.root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(out / "logs" / "run.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def clean_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s)).strip("_")


def canonical_col(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).strip().lower())


def dataset_of(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    joined = "/".join(parts)
    for key in ["aeeem", "githubpython", "github", "jira", "kamei", "promise", "relink"]:
        if key in parts or key in joined:
            return key
    return "unknown"


def discover_projects(root: Path) -> List[Path]:
    return sorted(
        [
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith("~$")
        ]
    )




def safe_trapezoid(y_values: np.ndarray, x_values: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y_values, x_values))
    return float(np.trapz(y_values, x_values))


def safe_spearman(a: Sequence[float], b: Sequence[float]) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    if len(aa) != len(bb) or len(aa) < 3:
        return np.nan
    if np.nanstd(aa) < EPS or np.nanstd(bb) < EPS:
        return np.nan
    try:
        r = spearmanr(aa, bb, nan_policy="omit").statistic
        return float(r) if np.isfinite(r) else np.nan
    except Exception:
        return np.nan






def jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


# -----------------------------------------------------------------------------
# 3. Dataset reading -- retained from the supplied MCS-LFSDP conventions
# -----------------------------------------------------------------------------
def candidate_labels_for_dataset(dataset: str) -> List[str]:
    preferred = LABELS.get(dataset, "")
    common = [
        "bug", "bugs", "Bug", "Bugs", "bug_count", "BugCount", "bugCount",
        "defect", "defects", "Defect", "Defects", "defect_count", "DefectCount",
        "defective", "Defective", "isDefective", "IsDefective", "is_defective",
        "contains_bug", "ContainsBug", "contains bug",
        "RealBug", "realBug", "real_bug",
        "fault", "Fault", "faults", "Faults", "faulty", "Faulty",
        "class", "Class", "label", "Label", "target", "Target",
        "y", "Y", "buggy", "Buggy",
    ]
    out: List[str] = []
    if preferred:
        out.append(preferred)
    for c in common:
        if c not in out:
            out.append(c)
    return out


def read_arff_loose(path: Path) -> pd.DataFrame:
    attrs: List[str] = []
    rows: List[str] = []
    in_data = False
    try:
        for line in path.read_text(errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if s.lower().startswith("@attribute"):
                m = re.match(
                    r"@attribute\s+(?:'([^']+)'|\"([^\"]+)\"|([^\s]+))",
                    s,
                    flags=re.I,
                )
                if m:
                    attrs.append(next(g for g in m.groups() if g is not None))
            elif s.lower().startswith("@data"):
                in_data = True
            elif in_data and not s.startswith("%"):
                rows.append(s)
        if attrs and rows:
            from io import StringIO
            df = pd.read_csv(
                StringIO("\n".join(rows)),
                header=None,
                na_values=["?", "NA", "NaN", "nan", ""],
            )
            if df.shape[1] == len(attrs):
                df.columns = attrs
            df.columns = [str(c).strip() for c in df.columns]
            return df
    except Exception:
        pass
    return pd.DataFrame()


def read_any_table_loose(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        try:
            df = pd.read_excel(path, na_values=["?", "NA", "NaN", "nan", ""])
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except Exception:
            return pd.DataFrame()
    if suffix == ".arff":
        return read_arff_loose(path)

    best_df = pd.DataFrame()
    for sep in [",", ";", "\t", r"\s+"]:
        try:
            df = pd.read_csv(
                path,
                sep=sep,
                engine="python",
                na_values=["?", "NA", "NaN", "nan", ""],
            )
            df.columns = [str(c).strip() for c in df.columns]
            if (
                best_df.empty
                or df.shape[1] > best_df.shape[1]
                or (df.shape[1] == best_df.shape[1] and df.shape[0] > best_df.shape[0])
            ):
                best_df = df
        except Exception:
            pass
    return best_df


def resolve_label_column(df: pd.DataFrame, dataset: str) -> str:
    if df.empty:
        return ""
    cols = list(df.columns)
    exact = {str(c): c for c in cols}
    lower = {str(c).lower().strip(): c for c in cols}
    canon = {canonical_col(c): c for c in cols}
    for cand in candidate_labels_for_dataset(dataset):
        if cand in exact:
            return str(exact[cand])
        lc = cand.lower().strip()
        if lc in lower:
            return str(lower[lc])
        cc = canonical_col(cand)
        if cc in canon:
            return str(canon[cc])
    if dataset in {"unknown", "promise", "relink"}:
        last = cols[-1]
        vals = df[last].dropna()
        if len(vals) > 0:
            svals = set(vals.astype(str).str.strip().str.lower().unique().tolist())
            binary_tokens = {
                "0", "1", "0.0", "1.0", "true", "false", "t", "f",
                "yes", "no", "y", "n", "buggy", "clean", "defective",
                "non-defective", "non defective", "nondefective",
                "faulty", "nonfaulty", "non-faulty", "non faulty",
            }
            numeric_vals = pd.to_numeric(vals, errors="coerce")
            numeric_unique = set(numeric_vals.dropna().astype(float).unique().tolist())
            is_binary_string = len(svals) <= 4 and svals.issubset(binary_tokens)
            is_binary_numeric = len(numeric_unique) <= 2 and numeric_unique.issubset({0.0, 1.0})
            if is_binary_string or is_binary_numeric:
                return str(last)
    return ""


def normalize_label(df: pd.DataFrame, label: str) -> Tuple[pd.DataFrame, str]:
    low = {str(c).lower().strip(): c for c in df.columns}
    if label not in df.columns:
        if label.lower().strip() in low:
            label = low[label.lower().strip()]
        else:
            return pd.DataFrame(), label
    y = df[label].copy()
    if pd.api.types.is_bool_dtype(y):
        df[label] = y.astype(int)
        df = df.dropna(subset=[label]).copy()
        df[label] = df[label].astype(int)
        return df, label

    ys = (
        y.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[\{\}\[\]\(\)\"']", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
    )
    mapping = {
        "1": 1, "1.0": 1, "true": 1, "t": 1, "yes": 1, "y": 1,
        "defective": 1, "defect": 1, "buggy": 1, "bug": 1, "bugs": 1,
        "faulty": 1, "fault": 1, "positive": 1, "pos": 1, "bad": 1,
        "fail": 1, "failed": 1,
        "0": 0, "0.0": 0, "false": 0, "f": 0, "no": 0, "n": 0,
        "clean": 0, "non-defective": 0, "non defective": 0, "nondefective": 0,
        "not defective": 0, "non-buggy": 0, "non buggy": 0, "nonbuggy": 0,
        "nonfaulty": 0, "non-faulty": 0, "non faulty": 0, "negative": 0,
        "neg": 0, "good": 0, "pass": 0, "passed": 0,
    }
    yy = ys.map(mapping)
    missing = yy.isna()
    if missing.any():
        yn = pd.to_numeric(ys[missing], errors="coerce")
        numeric_ok_idx = yn[yn.notna()].index
        yy.loc[numeric_ok_idx] = (yn.loc[numeric_ok_idx] > 0).astype(int)
    df[label] = yy
    df = df.dropna(subset=[label]).copy()
    if df.empty:
        return pd.DataFrame(), label
    df[label] = df[label].astype(int)
    return df, label


def is_leakage_or_identifier_column(col: str, label: str) -> bool:
    cc = canonical_col(col)
    lab = canonical_col(label)
    if cc == lab:
        return False
    exact_identifier = {
        "id", "moduleid", "fileid", "classid", "name", "filename",
        "filepath", "path", "class", "classname", "package", "project",
        "version", "label", "target", "y",
    }
    if cc in exact_identifier:
        return True
    for p in [r"bug", r"defect", r"fault", r"fix", r"issue", r"failure", r"failed", r"label", r"target", r"realbug", r"heubug"]:
        if re.search(p, cc):
            return True
    return False


def drop_leakage_columns(df: pd.DataFrame, label: str) -> Tuple[pd.DataFrame, List[str]]:
    dropped = []
    for c in list(df.columns):
        if c == label:
            continue
        if is_leakage_or_identifier_column(c, label):
            dropped.append(c)
    if dropped:
        df = df.drop(columns=dropped, errors="ignore")
    return df, dropped


def preprocess(path: Path) -> Tuple[pd.DataFrame, str, str, List[str]]:
    """
    Keep the supplied file/label-reading behavior, but make preprocessing match
    the finalized manuscript: remove identifiers/leakage fields, treat infinities
    as missing, median-impute later, and discard constants later. No label-based
    duplicate/conflict filtering is performed.
    """
    dataset = dataset_of(path)
    df = read_any_table_loose(path)
    if df.empty:
        return pd.DataFrame(), LABELS.get(dataset, ""), dataset, []
    df.columns = [str(c).strip() for c in df.columns]
    label = resolve_label_column(df, dataset)
    if not label:
        return pd.DataFrame(), LABELS.get(dataset, ""), dataset, []

    if dataset == "jira":
        df = df.drop(
            columns=[c for c in ["HeuBug", "HeuBugCount", "RealBugCount"] if c in df.columns and c != label],
            errors="ignore",
        )

    df, label = normalize_label(df, label)
    if df.empty or label not in df.columns:
        return pd.DataFrame(), label, dataset, []

    df, dropped_leakage = drop_leakage_columns(df, label)

    # Preserve genuine numeric measurements; do not manufacture numeric metrics
    # from arbitrary categorical identifiers.
    for c in list(df.columns):
        if c == label:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            converted = pd.to_numeric(df[c], errors="coerce")
            if converted.notna().sum() >= max(3, int(0.80 * len(converted))):
                df[c] = converted
            else:
                df = df.drop(columns=[c])
                dropped_leakage.append(c)

    numeric_df = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    if label not in numeric_df.columns:
        numeric_df[label] = df[label]
    feature_cols = [c for c in numeric_df.columns if c != label]
    numeric_df = numeric_df[feature_cols + [label]].copy()
    if len(feature_cols) < 1 or len(numeric_df) < 5 or numeric_df[label].nunique() < 2:
        return pd.DataFrame(), label, dataset, dropped_leakage
    return numeric_df.reset_index(drop=True), label, dataset, dropped_leakage


# -----------------------------------------------------------------------------
# 4. Predefined semantic mapping and risk orientations
# -----------------------------------------------------------------------------

# Exact-name overrides are intentionally visible and label-independent. Extend this
# dictionary in the replication package when a dataset contains a metric whose
# semantics cannot be resolved from the fixed rules below.
# Values: metric canonical name -> (view, orientation, rationale)
# orientation: +1 upper-tail risk, -1 lower-tail risk, 0 two-sided, None graph-only.
MURSA_METRIC_OVERRIDES: Dict[str, Tuple[str, Optional[int], str]] = {
    "tcc": ("structural_burden", -1, "higher cohesion is protective"),
    "lcc": ("structural_burden", -1, "higher cohesion is protective"),
    "dit": ("dependency_exposure", +1, "deeper inheritance increases exposure"),
    "noc": ("dependency_exposure", +1, "more inheritance dependents increase exposure"),
    "cbo": ("dependency_exposure", +1, "greater coupling increases exposure"),
    "rfc": ("dependency_exposure", +1, "larger response/dependency set increases exposure"),
    "lcom": ("structural_burden", +1, "greater lack of cohesion increases structural burden"),
    "wmc": ("structural_burden", +1, "greater weighted method complexity increases burden"),
    "loc": ("structural_burden", +1, "larger modules carry greater structural burden"),
    "ncss": ("structural_burden", +1, "larger modules carry greater structural burden"),
    "npm": ("structural_burden", +1, "more public methods increase structural surface"),
    "lcom3": ("structural_burden", +1, "greater lack of cohesion increases structural burden"),
    "cam": ("structural_burden", -1, "greater cohesion among methods is protective"),
    "amc": ("structural_burden", +1, "greater average method complexity increases burden"),
    "maxcc": ("structural_burden", +1, "greater maximum cyclomatic complexity increases burden"),
    "avgcc": ("structural_burden", +1, "greater average cyclomatic complexity increases burden"),
    "ca": ("dependency_exposure", +1, "greater afferent coupling increases dependency exposure"),
    "ce": ("dependency_exposure", +1, "greater efferent coupling increases dependency exposure"),
    "ic": ("dependency_exposure", +1, "greater inheritance coupling increases dependency exposure"),
    "cbm": ("dependency_exposure", +1, "greater coupling between methods increases dependency exposure"),
    "moa": ("dependency_exposure", +1, "greater aggregation increases dependency exposure"),
    "age": ("evolutionary_instability", -1, "more recent change history implies higher instability"),
    "exp": ("coordination_complexity", -1, "greater developer experience is protective"),
    "rexp": ("coordination_complexity", -1, "greater recent experience is protective"),
    "sexp": ("coordination_complexity", -1, "greater subsystem experience is protective"),
}

EVOLUTION_EXACT = {
    "la", "ld", "lt", "nd", "nf", "ns", "age", "churn", "changes", "change",
    "revision", "revisions", "entropy", "added", "deleted", "modified", "delta",
}
COORDINATION_EXACT = {
    "ndev", "nuc", "exp", "rexp", "sexp", "developer", "developers", "author",
    "authors", "owner", "owners", "ownership", "minor", "major", "contributors",
}
DEPENDENCY_EXACT = {
    "cbo", "rfc", "dit", "noc", "ca", "ce", "fanin", "fanout", "fanin", "fanout",
    "degree", "pagerank", "betweenness", "centrality", "children", "parents",
}


def map_metric_to_view(metric: str) -> Tuple[str, str]:
    """Deterministic, disjoint metric-to-view mapping fixed before evaluation."""
    c = canonical_col(metric)
    low = str(metric).strip().lower()
    if c in MURSA_METRIC_OVERRIDES:
        return MURSA_METRIC_OVERRIDES[c][0], "exact_override"

    if c in COORDINATION_EXACT or re.search(r"owner|developer|author|contrib|experience|ndev|nuc|rexp|sexp", low):
        return "coordination_complexity", "coordination_rule"
    if c in EVOLUTION_EXACT or re.search(r"churn|change|revision|commit|entropy|added|deleted|modified|delta", low):
        return "evolutionary_instability", "evolution_rule"
    if c in DEPENDENCY_EXACT or re.search(r"coupl|dependency|central|pagerank|between|fanin|fanout|inherit|callgraph|children|parent", low):
        return "dependency_exposure", "dependency_rule"

    # Remaining retained measurements are assigned to structural burden. This
    # includes size, complexity, cohesion, and other static code measurements.
    return "structural_burden", "structural_default"


def metric_orientation(metric: str, view: str) -> Tuple[Optional[int], str]:
    """Fixed semantic orientation; ambiguous metrics remain graph-only (None)."""
    c = canonical_col(metric)
    low = str(metric).strip().lower()
    if c in MURSA_METRIC_OVERRIDES:
        return MURSA_METRIC_OVERRIDES[c][1], MURSA_METRIC_OVERRIDES[c][2]

    # Clear lower-tail protective measures.
    if re.search(r"(^|[^a-z])(tcc|lcc)([^a-z]|$)", low) or c in {"cohesion", "tightclasscohesion", "looseclasscohesion"}:
        return -1, "higher cohesion is protective"
    if c in {"exp", "rexp", "sexp"} or re.search(r"experience", low):
        return -1, "greater developer experience is protective"
    if c == "age" or c in {"avgage", "meanage", "fileage"}:
        return -1, "greater age since recent change is treated as protective"

    # Clear upper-tail burden/instability/exposure measures.
    upper_patterns = [
        r"loc", r"line", r"ncss", r"size", r"length", r"statement", r"stmt",
        r"complex", r"cyclo", r"halstead", r"volume", r"difficulty", r"effort",
        r"branch", r"decision", r"nest", r"wmc", r"lcom",
        r"churn", r"change", r"revision", r"commit", r"entropy", r"added",
        r"deleted", r"modified", r"delta", r"ndev", r"nuc", r"minor", r"contrib",
        r"coupl", r"cbo", r"rfc", r"fanin", r"fanout", r"dependency", r"degree",
        r"central", r"pagerank", r"between", r"call", r"inherit", r"dit", r"noc",
        r"children", r"parent", r"import", r"export", r"method", r"field", r"attribute",
    ]
    if any(re.search(p, low) for p in upper_patterns):
        return +1, "larger values indicate greater burden/instability/exposure"

    # Ambiguous metrics can shape local neighborhoods without entering direct risk.
    return None, "no unambiguous directional interpretation; graph-only"




def build_view_spec(names: List[str]) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    views: Dict[str, Dict[str, Any]] = {
        v: {"graph_indices": [], "risk_indices": [], "orientations": {}, "metrics": []}
        for v in VIEW_ORDER
    }
    mapping_rows: List[Dict[str, Any]] = []
    for j, name in enumerate(names):
        view, map_reason = map_metric_to_view(name)
        orientation, orient_reason = metric_orientation(name, view)
        views[view]["graph_indices"].append(j)
        views[view]["metrics"].append(name)
        if orientation is not None:
            views[view]["risk_indices"].append(j)
            views[view]["orientations"][j] = int(orientation)
        mapping_rows.append(
            {
                "metric_index": j,
                "metric": name,
                "view": view,
                "view_short": VIEW_SHORT[view],
                "orientation": np.nan if orientation is None else int(orientation),
                "mapping_reason": map_reason,
                "orientation_reason": orient_reason,
                "direct_risk_metric": int(orientation is not None),
                "graph_metric": 1,
            }
        )
    # Active view requires at least one risk-oriented metric, exactly as methodology.
    active = {
        v: meta for v, meta in views.items()
        if len(meta["risk_indices"]) > 0
    }
    return active, mapping_rows


def make_project(path: Path) -> Optional[Dict[str, Any]]:
    df, label, dataset, dropped_leakage = preprocess(path)
    if df.empty:
        return None

    y = df[label].astype(int).to_numpy()
    Xdf = df.drop(columns=[label]).copy()
    try:
        X = SimpleImputer(strategy="median").fit_transform(Xdf)
        Xdf = pd.DataFrame(X, columns=list(Xdf.columns))
    except Exception:
        return None

    try:
        vt = VarianceThreshold(0.0)
        X = vt.fit_transform(X)
        names = [c for c, keep in zip(list(Xdf.columns), vt.get_support()) if keep]
        Xdf = pd.DataFrame(X, columns=names)
    except Exception:
        names = list(Xdf.columns)
        X = Xdf.to_numpy(float)

    if X.shape[1] < 1 or len(np.unique(y)) < 2:
        return None

    views, mapping_rows = build_view_spec(names)
    if not views:
        return None

    return {
        "dataset": dataset,
        "project": path.stem,
        "path": str(path),
        "X": np.asarray(X, dtype=float),
        "y": np.asarray(y, dtype=int),
        "Xdf": Xdf,
        "names": names,
        "views": views,
        "mapping_rows": mapping_rows,
        "module": np.array([f"m{i}" for i in range(len(y))]),
        "label": label,
        "dropped_leakage_columns": dropped_leakage,
    }

# -----------------------------------------------------------------------------
# 5. Directional view evidence
# -----------------------------------------------------------------------------






# -----------------------------------------------------------------------------
# 6. Dependence-aware cross-view coupling
# -----------------------------------------------------------------------------






# -----------------------------------------------------------------------------
# 7. Multi-view neighborhood construction
# -----------------------------------------------------------------------------




# -----------------------------------------------------------------------------
# 8. Continuous graph-based risk refinement
# -----------------------------------------------------------------------------




# -----------------------------------------------------------------------------
# 9. Exact view-level attribution
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# 10. Unsupervised Otsu decision
# -----------------------------------------------------------------------------



# -----------------------------------------------------------------------------
# 11. Complete MURSA predictor
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# 12. Evaluation and statistical utilities
# -----------------------------------------------------------------------------
def stable_desc_order(score: np.ndarray) -> np.ndarray:
    return np.argsort(-np.asarray(score, dtype=float), kind="mergesort")


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y, score))
    except Exception:
        return np.nan


def evaluate_score_variant(d: Dict[str, Any], score: np.ndarray) -> Dict[str, Any]:
    pred, threshold_info = binary_decision(score)
    try:
        mcc = float(matthews_corrcoef(d["y"], pred))
    except Exception:
        mcc = 0.0
    return {
        "roc_auc": safe_auc(d["y"], score),
        "mcc": mcc,
        **threshold_info,
    }


def deterministic_rng(base_seed: int, *parts: Any) -> np.random.Generator:
    token = "|".join([str(base_seed)] + [str(x) for x in parts])
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") % (2**32)
    return np.random.default_rng(seed)


def vargha_delaney_a12(x: Sequence[float], y: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    gt = 0.0
    eq = 0.0
    tol = 1e-12
    for val in a:
        close = np.isclose(val, b, rtol=tol, atol=tol)
        gt += float(np.sum((val > b) & (~close)))
        eq += float(np.sum(close))
    return float((gt + 0.5 * eq) / (len(a) * len(b)))


def effect_magnitude(a12: float) -> str:
    if not np.isfinite(a12):
        return "NA"
    strength = max(float(a12), 1.0 - float(a12))
    if strength < 0.56:
        return "N"
    if strength < 0.64:
        return "S"
    if strength < 0.71:
        return "M"
    return "L"


def holm_adjust(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    valid = np.where(np.isfinite(p))[0]
    if len(valid) == 0:
        return out
    order = valid[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * p[idx])
        running = max(running, adj)
        out[idx] = running
    return out


def safe_wilcoxon(x: Sequence[float], y: Sequence[float], alternative: str = "two-sided") -> float:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    if len(a) == 0:
        return np.nan
    diff = a - b
    if np.all(np.abs(diff) <= EPS):
        return 1.0
    try:
        return float(wilcoxon(a, b, alternative=alternative, zero_method="wilcox").pvalue)
    except Exception:
        return np.nan


def paired_variant_statistics(
    df: pd.DataFrame,
    variant_col: str,
    reference: str,
    metrics: Sequence[str] = ("roc_auc", "mcc"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    project_key = ["dataset", "project"]
    variants = [v for v in df[variant_col].dropna().unique().tolist() if v != reference]
    friedman_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []

    for metric in metrics:
        pivot = df.pivot_table(index=project_key, columns=variant_col, values=metric, aggfunc="mean")
        available = [reference] + [v for v in variants if v in pivot.columns]
        common = pivot[available].dropna()
        if len(common) >= 2 and len(available) >= 3:
            try:
                stat, p = friedmanchisquare(*[common[v].to_numpy(float) for v in available])
            except Exception:
                stat, p = np.nan, np.nan
        else:
            stat, p = np.nan, np.nan
        friedman_rows.append(
            {
                "metric": metric,
                "n_projects": int(len(common)),
                "n_variants": int(len(available)),
                "friedman_statistic": float(stat) if np.isfinite(stat) else np.nan,
                "friedman_p": float(p) if np.isfinite(p) else np.nan,
                "kendall_w": float(stat / (len(common) * (len(available)-1))) if np.isfinite(stat) else np.nan,
            }
        )

        temp: List[Dict[str, Any]] = []
        raw_p: List[float] = []
        for v in variants:
            if v not in pivot.columns or reference not in pivot.columns:
                continue
            pair = pivot[[reference, v]].dropna()
            p_raw = safe_wilcoxon(pair[reference], pair[v])
            raw_p.append(p_raw)
            temp.append(
                {
                    "metric": metric,
                    "reference": reference,
                    "comparison": v,
                    "n_projects": int(len(pair)),
                    "reference_mean": float(pair[reference].mean()) if len(pair) else np.nan,
                    "comparison_mean": float(pair[v].mean()) if len(pair) else np.nan,
                    "mean_difference": float((pair[reference] - pair[v]).mean()) if len(pair) else np.nan,
                    "wilcoxon_p_raw": p_raw,
                    "a12": vargha_delaney_a12(pair[reference], pair[v]),
                }
            )
        adjusted = holm_adjust(raw_p)
        for row, padj in zip(temp, adjusted):
            row["wilcoxon_p_holm"] = padj
            row["effect_magnitude"] = effect_magnitude(row["a12"])
            row["effect_direction"] = (
                "reference" if row["a12"] > 0.5 + 1e-12
                else "comparison" if row["a12"] < 0.5 - 1e-12
                else "tie"
            )
            pair_rows.append(row)

    return pd.DataFrame(friedman_rows), pd.DataFrame(pair_rows)


def copy_views(views: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for v, meta in views.items():
        out[v] = {
            "graph_indices": list(meta["graph_indices"]),
            "risk_indices": list(meta["risk_indices"]),
            "orientations": dict(meta["orientations"]),
            "metrics": list(meta.get("metrics", [])),
        }
    return out


def project_with_views(d: Dict[str, Any], views: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(d)
    out["views"] = views
    return out


def build_views_from_partition(
    d: Dict[str, Any],
    keys: List[str],
    groups: Dict[str, List[int]],
    orientation_by_index: Dict[int, int],
) -> Dict[str, Dict[str, Any]]:
    views: Dict[str, Dict[str, Any]] = {}
    for v in keys:
        g_idx = list(groups[v])
        r_idx = [j for j in g_idx if j in orientation_by_index]
        if not r_idx:
            continue
        views[v] = {
            "graph_indices": g_idx,
            "risk_indices": r_idx,
            "orientations": {j: orientation_by_index[j] for j in r_idx},
            "metrics": [d["names"][j] for j in g_idx],
        }
    return views


def random_matched_partition_views(
    d: Dict[str, Any],
    rng: np.random.Generator,
    max_attempts: int = 1000,
) -> Optional[Dict[str, Dict[str, Any]]]:
    keys = [v for v in VIEW_ORDER if v in d["views"]]
    if len(keys) <= 1:
        return None
    sizes = {v: len(d["views"][v]["graph_indices"]) for v in keys}
    pool = [j for v in keys for j in d["views"][v]["graph_indices"]]
    orientation_by_index = {
        j: int(d["views"][v]["orientations"][j])
        for v in keys
        for j in d["views"][v]["risk_indices"]
    }
    for _ in range(max_attempts):
        perm = np.asarray(pool, dtype=int).copy()
        rng.shuffle(perm)
        groups: Dict[str, List[int]] = {}
        cursor = 0
        valid = True
        for v in keys:
            size = sizes[v]
            group = perm[cursor:cursor + size].astype(int).tolist()
            cursor += size
            groups[v] = group
            if not any(j in orientation_by_index for j in group):
                valid = False
                break
        if valid:
            views = build_views_from_partition(d, keys, groups, orientation_by_index)
            if len(views) == len(keys):
                return views
    return None


# -----------------------------------------------------------------------------
# 13. RQ2: component validity
# -----------------------------------------------------------------------------
def run_rq2_ablation(
    d: Dict[str, Any],
    full: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    fixed_rows: List[Dict[str, Any]] = []
    random_draw_rows: List[Dict[str, Any]] = []

    def add_fixed(name: str, score: np.ndarray, role: str) -> None:
        row = {
            "dataset": d["dataset"],
            "project": d["project"],
            "variant": name,
            "role": role,
            "n_modules": len(d["y"]),
            "active_views": len(full["phi_keys"]),
        }
        row.update(evaluate_score_variant(d, score))
        fixed_rows.append(row)

    # 1. Directional-evidence ablation: generic two-sided extremeness.
    unoriented_views = copy_views(d["views"])
    for v in unoriented_views:
        for j in unoriented_views[v]["risk_indices"]:
            unoriented_views[v]["orientations"][j] = 0
    d_unoriented = project_with_views(d, unoriented_views)
    ev_unoriented = compute_view_evidence(d_unoriented)
    r_unoriented = {v: ev_unoriented[v]["r"] for v in VIEW_ORDER if v in ev_unoriented}
    coupling_unoriented = couple_views(r_unoriented)
    s_unoriented, _, _ = refine_vector(coupling_unoriented["b"], full["P"], args.beta, args.tol, args.max_iter)
    add_fixed(
        "TwoSidedExtremeness",
        s_unoriented,
        "all risk-oriented metrics use o=0, testing directional engineering evidence against generic extremeness",
    )

    # 2. Pooled directional evidence, removing semantic views entirely.
    pooled = pooled_directional_score(full["view_evidence"])
    add_fixed(
        "PooledDirectional",
        pooled,
        "all directional metric evidence pooled into one score, removing semantic views, coupling, and graph refinement",
    )

    # 3. Direct semantic views only.
    add_fixed(
        "DirectViews_c",
        full["coupling"]["c"],
        "semantic view evidence c without dependence coupling or graph refinement",
    )

    # 4. Dependence-aware coupling without graph refinement.
    add_fixed(
        "Coupled_b",
        full["coupling"]["b"],
        "semantic views with dependence-aware coupling b but no graph refinement",
    )

    # 5. Graph refinement without dependence-aware coupling.
    s_graph_only, _, _ = refine_vector(full["coupling"]["c"], full["P"], args.beta, args.tol, args.max_iter)
    add_fixed(
        "GraphOnly_refine_c",
        s_graph_only,
        "semantic views with graph refinement of c but without dependence-aware coupling",
    )

    # 6. Matched-size random partitions. Full downstream MURSA is rerun.
    random_metrics: List[Dict[str, float]] = []
    if len(full["phi_keys"]) > 1 and args.random_partition_draws > 0:
        for draw in range(args.random_partition_draws):
            rng = deterministic_rng(args.seed, d["dataset"], d["project"], "rq2_random_partition", draw)
            views_rand = random_matched_partition_views(d, rng)
            if views_rand is None:
                continue
            d_rand = project_with_views(d, views_rand)
            rand_full = mursa_predict(
                d_rand,
                beta=args.beta,
                tol=args.tol,
                max_iter=args.max_iter,
                chunk_size=args.distance_chunk_size,
            )
            ev = evaluate_score_variant(d, rand_full["s"])
            random_metrics.append(ev)
            random_draw_rows.append(
                {
                    "dataset": d["dataset"],
                    "project": d["project"],
                    "draw": draw + 1,
                    "seed_base": args.seed,
                    "active_views": len(rand_full["phi_keys"]),
                    "metric_assignment": json.dumps({v: [d["names"][j] for j in meta["graph_indices"]] for v, meta in views_rand.items()}),
                    "roc_auc": ev["roc_auc"],
                    "mcc": ev["mcc"],
                }
            )
    if random_metrics:
        row = {
            "dataset": d["dataset"],
            "project": d["project"],
            "variant": "RandomPartitionsMean",
            "role": "mean over matched-size random metric partitions with preserved metric orientations and active-view count",
            "n_modules": len(d["y"]),
            "active_views": len(full["phi_keys"]),
            "random_partition_draws_completed": len(random_metrics),
            "roc_auc": float(np.mean([r["roc_auc"] for r in random_metrics])),
            "mcc": float(np.mean([r["mcc"] for r in random_metrics])),
            "threshold": np.nan,
            "threshold_degenerate_fallback": np.nan,
            "predicted_risk_proportion": np.nan,
        }
        fixed_rows.append(row)

    # 7. Full MURSA reference.
    add_fixed(
        "MURSA",
        full["s"],
        "full directional evidence, semantic views, dependence-aware coupling, and graph refinement",
    )
    return fixed_rows, random_draw_rows


# -----------------------------------------------------------------------------
# 14. RQ3: robustness
# -----------------------------------------------------------------------------
def fuse_selected_transitions(P_by_view: Dict[str, sparse.csr_matrix], keys: List[str]) -> sparse.csr_matrix:
    if not keys:
        raise ValueError("Cannot fuse an empty view set.")
    P = P_by_view[keys[0]].copy().multiply(0.0)
    for key in keys:
        P = P + P_by_view[key]
    return (P * (1.0 / len(keys))).tocsr()


def run_rq3_parameter_sensitivity(
    d: Dict[str, Any],
    full: Dict[str, Any],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n = len(d["y"])
    default_eval = evaluate_score_variant(d, full["s"])
    base_k = full["k"]

    k_settings = [
        ("0.5logn", int(math.ceil(0.5 * math.log(max(n, 2))))),
        ("logn", int(math.ceil(math.log(max(n, 2))))),
        ("2logn", int(math.ceil(2.0 * math.log(max(n, 2))))),
    ]
    k_settings = [
        (label, int(min(max(1, kval), max(1, n - 1))))
        for label, kval in k_settings
    ]

    for setting_label, kval in k_settings:
        t0 = time.perf_counter()
        if kval == base_k:
            Pk = full["P"]
            graph_sec = 0.0
        else:
            tg = time.perf_counter()
            Pk, _, _ = construct_multiview_graph(d, full["view_evidence"], kval, args.distance_chunk_size)
            graph_sec = time.perf_counter() - tg
        s, it, diff = refine_vector(full["coupling"]["b"], Pk, args.beta, args.tol, args.max_iter)
        ev = evaluate_score_variant(d, s)
        rows.append(
            {
                "dataset": d["dataset"],
                "project": d["project"],
                "parameter": "k",
                "value": kval,
                "value_label": setting_label,
                "is_default": int(setting_label == "logn"),
                "runtime_sec": time.perf_counter() - t0,
                "graph_rebuild_sec": graph_sec,
                "refinement_iterations": it,
                "refinement_final_residual": diff,
                "roc_auc": ev["roc_auc"],
                "mcc": ev["mcc"],
                "roc_auc_delta_from_default": ev["roc_auc"] - default_eval["roc_auc"],
                "mcc_delta_from_default": ev["mcc"] - default_eval["mcc"],
            }
        )

    for beta in [0.0, 0.25, 0.5, 0.75, 0.9]:
        t0 = time.perf_counter()
        s, it, diff = refine_vector(full["coupling"]["b"], full["P"], beta, args.tol, args.max_iter)
        ev = evaluate_score_variant(d, s)
        rows.append(
            {
                "dataset": d["dataset"],
                "project": d["project"],
                "parameter": "beta",
                "value": beta,
                "value_label": f"{beta:g}",
                "is_default": int(abs(beta - args.beta) < 1e-12),
                "runtime_sec": time.perf_counter() - t0,
                "graph_rebuild_sec": 0.0,
                "refinement_iterations": it,
                "refinement_final_residual": diff,
                "roc_auc": ev["roc_auc"],
                "mcc": ev["mcc"],
                "roc_auc_delta_from_default": ev["roc_auc"] - default_eval["roc_auc"],
                "mcc_delta_from_default": ev["mcc"] - default_eval["mcc"],
            }
        )
    return rows


def run_rq3_view_availability(
    d: Dict[str, Any],
    full: Dict[str, Any],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    keys = [v for v in VIEW_ORDER if v in full["phi_keys"]]
    # Evaluate every nonempty subset of each project's active views.
    if not keys:
        return rows
    default_eval = evaluate_score_variant(d, full["s"])
    for r in range(1, len(keys) + 1):
        for subset_tuple in itertools.combinations(keys, r):
            subset = list(subset_tuple)
            r_sub = {v: full["r_by_view"][v] for v in subset}
            coupling_sub = couple_views(r_sub)
            P_sub = fuse_selected_transitions(full["P_by_view"], subset)
            s_sub, it, diff = refine_vector(coupling_sub["b"], P_sub, args.beta, args.tol, args.max_iter)
            ev = evaluate_score_variant(d, s_sub)
            rows.append(
                {
                    "dataset": d["dataset"],
                    "project": d["project"],
                    "view_count": len(subset),
                    "view_subset": ",".join(subset),
                    "view_subset_short": "+".join(VIEW_SHORT[v] for v in subset),
                    "is_full_view_set": int(len(subset) == len(keys)),
                    "refinement_iterations": it,
                    "refinement_final_residual": diff,
                    "roc_auc": ev["roc_auc"],
                    "mcc": ev["mcc"],
                    "roc_auc_delta_from_full": ev["roc_auc"] - default_eval["roc_auc"],
                    "mcc_delta_from_full": ev["mcc"] - default_eval["mcc"],
                }
            )
    return rows


def run_rq3_orientation_stress(
    d: Dict[str, Any],
    full: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    draw_rows: List[Dict[str, Any]] = []
    aggregate_rows: List[Dict[str, Any]] = []
    default_eval = evaluate_score_variant(d, full["s"])
    one_sided = [
        (v, j)
        for v in VIEW_ORDER
        if v in d["views"]
        for j in d["views"][v]["risk_indices"]
        if d["views"][v]["orientations"].get(j) in (-1, +1)
    ]
    if not one_sided or args.orientation_draws <= 0:
        return draw_rows, aggregate_rows

    for frac in [0.10, 0.20]:
        metrics: List[Tuple[float, float]] = []
        n_flip = min(len(one_sided), max(1, int(round(frac * len(one_sided)))))
        for draw in range(args.orientation_draws):
            rng = deterministic_rng(args.seed, d["dataset"], d["project"], "rq3_orientation", frac, draw)
            chosen = rng.choice(len(one_sided), size=n_flip, replace=False)
            views_pert = copy_views(d["views"])
            flipped_names: List[str] = []
            for idx in np.atleast_1d(chosen):
                v, j = one_sided[int(idx)]
                old = int(views_pert[v]["orientations"][j])
                views_pert[v]["orientations"][j] = -old
                flipped_names.append(d["names"][j])
            d_pert = project_with_views(d, views_pert)
            ev_pert = compute_view_evidence(d_pert)
            r_pert = {v: ev_pert[v]["r"] for v in VIEW_ORDER if v in ev_pert}
            coupling_pert = couple_views(r_pert)
            # Mapping and graph coordinates are unchanged, so the original fused graph
            # is reused. Only risk-direction evidence is perturbed.
            s_pert, _, _ = refine_vector(coupling_pert["b"], full["P"], args.beta, args.tol, args.max_iter)
            ev = evaluate_score_variant(d, s_pert)
            actual_frac = n_flip / len(one_sided)
            draw_rows.append(
                {
                    "dataset": d["dataset"],
                    "project": d["project"],
                    "requested_flip_fraction": frac,
                    "actual_flip_fraction": actual_frac,
                    "n_one_sided_orientations": len(one_sided),
                    "n_flipped": n_flip,
                    "draw": draw + 1,
                    "flipped_metrics": json.dumps(flipped_names),
                    "seed_base": args.seed,
                    "roc_auc": ev["roc_auc"],
                    "mcc": ev["mcc"],
                    "roc_auc_delta_from_default": ev["roc_auc"] - default_eval["roc_auc"],
                    "mcc_delta_from_default": ev["mcc"] - default_eval["mcc"],
                }
            )
            metrics.append((ev["roc_auc"], ev["mcc"]))
        if metrics:
            arrm = np.asarray(metrics, dtype=float)
            aggregate_rows.append(
                {
                    "dataset": d["dataset"],
                    "project": d["project"],
                    "requested_flip_fraction": frac,
                    "actual_flip_fraction": n_flip / len(one_sided),
                    "draws_completed": len(metrics),
                    "roc_auc_mean": float(np.mean(arrm[:, 0])),
                    "roc_auc_std": float(np.std(arrm[:, 0], ddof=1)) if len(arrm) > 1 else 0.0,
                    "mcc_mean": float(np.mean(arrm[:, 1])),
                    "mcc_std": float(np.std(arrm[:, 1], ddof=1)) if len(arrm) > 1 else 0.0,
                    "roc_auc_mean_delta_from_default": float(np.mean(arrm[:, 0]) - default_eval["roc_auc"]),
                    "mcc_mean_delta_from_default": float(np.mean(arrm[:, 1]) - default_eval["mcc"]),
                }
            )
    return draw_rows, aggregate_rows


def run_rq3_threshold(d: Dict[str, Any], full: Dict[str, Any], metrics: Dict[str, Any]) -> Dict[str, Any]:
    prevalence = float(np.mean(d["y"]))
    predicted = float(full["threshold_info"]["predicted_risk_proportion"])
    return {
        "dataset": d["dataset"],
        "project": d["project"],
        "n_modules": len(d["y"]),
        "observed_defect_prevalence_evaluation_only": prevalence,
        "predicted_risk_proportion": predicted,
        "predicted_minus_observed_evaluation_only": predicted - prevalence,
        "absolute_proportion_difference_evaluation_only": abs(predicted - prevalence),
        "otsu_threshold": float(full["tau"]),
        "degenerate_all_non_risky_fallback": int(full["threshold_info"]["threshold_degenerate_fallback"]),
        "roc_auc": metrics["roc_auc"],
        "mcc": metrics["mcc"],
    }


def run_rq3_runtime(d: Dict[str, Any], full: Dict[str, Any], load_sec: float) -> Dict[str, Any]:
    graph_nnz = int(sum(info.get("nnz", 0) for info in full["graph_info"].values()))
    sum_n2dm = int(
        sum((len(d["y"]) ** 2) * len(full["view_evidence"][v]["graph_indices"]) for v in full["phi_keys"])
    )
    row = {
        "dataset": d["dataset"],
        "project": d["project"],
        "n_modules": len(d["y"]),
        "n_metrics": d["X"].shape[1],
        "active_views": len(full["phi_keys"]),
        "k": full["k"],
        "total_view_graph_nnz": graph_nnz,
        "complexity_proxy_sum_n2dm": sum_n2dm,
        "load_preprocess_sec": float(load_sec),
        "refinement_iterations": full["refinement_iterations"],
        "attribution_iterations": full["attribution_iterations"],
    }
    row.update(full["timing"])
    row["end_to_end_project_sec"] = float(load_sec + full["timing"]["mursa_total_sec"])
    return row


# -----------------------------------------------------------------------------
# 15. RQ4: attribution faithfulness and stability
# -----------------------------------------------------------------------------
def risk_rank_position(score: np.ndarray) -> np.ndarray:
    """Project-relative rank position in (0,1), with larger values meaning higher risk."""
    return empirical_midrank(np.asarray(score, dtype=float))


def run_rq4_faithfulness(
    d: Dict[str, Any],
    full: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    keys = list(full["phi_keys"])
    if len(keys) <= 1:
        return [], None

    n = len(d["y"])
    full_rank = risk_rank_position(full["s"])
    effect_matrix = np.zeros((n, len(keys)), dtype=float)
    module_view_rows: List[Dict[str, Any]] = []

    for m_idx, m in enumerate(keys):
        remaining = [v for v in keys if v != m]
        coupling_minus = couple_views({v: full["r_by_view"][v] for v in remaining})
        P_minus = fuse_selected_transitions(full["P_by_view"], remaining)
        s_minus, _, _ = refine_vector(coupling_minus["b"], P_minus, args.beta, args.tol, args.max_iter)
        minus_rank = risk_rank_position(s_minus)
        removal_effect = full_rank - minus_rank
        effect_matrix[:, m_idx] = removal_effect
        attr = full["phi_refined"][:, m_idx]
        for i in range(n):
            module_view_rows.append(
                {
                    "dataset": d["dataset"],
                    "project": d["project"],
                    "module_id": d["module"][i],
                    "view": m,
                    "view_short": VIEW_SHORT[m],
                    "refined_attribution": float(attr[i]),
                    "full_risk_score": float(full["s"][i]),
                    "leave_one_view_out_score": float(s_minus[i]),
                    "full_risk_rank_position": float(full_rank[i]),
                    "leave_one_view_out_rank_position": float(minus_rank[i]),
                    "actual_rank_drop_when_view_removed": float(removal_effect[i]),
                }
            )

    attrs_flat = full["phi_refined"].reshape(-1)
    effects_flat = effect_matrix.reshape(-1)
    faith_corr = safe_spearman(attrs_flat, effects_flat)
    dominant_idx = np.argmax(full["phi_refined"], axis=1)
    dominant_effect = effect_matrix[np.arange(n), dominant_idx]
    nondominant_effect = np.array(
        [np.mean(np.delete(effect_matrix[i], dominant_idx[i])) for i in range(n)],
        dtype=float,
    )
    project_row = {
        "dataset": d["dataset"],
        "project": d["project"],
        "n_modules": n,
        "active_views": len(keys),
        "faithfulness_spearman_attr_vs_actual_rank_effect": faith_corr,
        "dominant_view_mean_rank_drop": float(np.mean(dominant_effect)),
        "nondominant_views_mean_rank_drop": float(np.mean(nondominant_effect)),
        "dominant_minus_nondominant_mean_rank_drop": float(np.mean(dominant_effect - nondominant_effect)),
        "dominant_effect_greater_fraction": float(np.mean(dominant_effect > nondominant_effect)),
        "dominant_maximum_agreement": float(np.mean(dominant_effect == effect_matrix.max(axis=1))),
        "uniform_choice_maximum_chance": float(np.mean(np.sum(effect_matrix == effect_matrix.max(axis=1, keepdims=True), axis=1) / len(keys))),
        "dominant_effect_equal_fraction": float(np.mean(np.isclose(dominant_effect, nondominant_effect))),
    }
    return module_view_rows, project_row


def make_subsample_project(d: Dict[str, Any], indices: np.ndarray) -> Optional[Dict[str, Any]]:
    idx = np.asarray(indices, dtype=int)
    X = np.asarray(d["X"][idx], dtype=float)
    y = np.asarray(d["y"][idx], dtype=int)
    module = np.asarray(d["module"][idx])
    if len(idx) < 5:
        return None
    variances = np.nanvar(X, axis=0)
    keep = np.isfinite(variances) & (variances > 0.0)
    if not np.any(keep):
        return None
    X = X[:, keep]
    names = [name for name, flag in zip(d["names"], keep) if flag]
    views, mapping_rows = build_view_spec(names)
    if not views:
        return None
    return {
        "dataset": d["dataset"],
        "project": d["project"],
        "path": d["path"],
        "X": X,
        "y": y,
        "Xdf": pd.DataFrame(X, columns=names),
        "names": names,
        "views": views,
        "mapping_rows": mapping_rows,
        "module": module,
        "label": d["label"],
        "dropped_leakage_columns": d["dropped_leakage_columns"],
    }


def run_rq4_stability(
    d: Dict[str, Any],
    full: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    draw_rows: List[Dict[str, Any]] = []
    if args.stability_draws <= 0 or len(d["y"]) < 6 or len(full["phi_keys"]) <= 1:
        return draw_rows, None

    n = len(d["y"])
    keep_n = min(n - 1, max(5, int(round(args.subsample_fraction * n))))
    full_dom_idx = np.argmax(full["phi_refined"], axis=1)
    full_dom = np.asarray([full["phi_keys"][j] for j in full_dom_idx], dtype=object)

    for draw in range(args.stability_draws):
        rng = deterministic_rng(args.seed, d["dataset"], d["project"], "rq4_subsample", draw)
        idx = np.sort(rng.choice(n, size=keep_n, replace=False))
        subd = make_subsample_project(d, idx)
        if subd is None:
            continue
        try:
            subfull = mursa_predict(
                subd,
                beta=args.beta,
                tol=args.tol,
                max_iter=args.max_iter,
                chunk_size=args.distance_chunk_size,
            )
        except Exception:
            continue
        sub_dom_idx = np.argmax(subfull["phi_refined"], axis=1)
        sub_dom = np.asarray([subfull["phi_keys"][j] for j in sub_dom_idx], dtype=object)
        agreement = sub_dom == full_dom[idx]
        draw_rows.append(
            {
                "dataset": d["dataset"],
                "project": d["project"],
                "draw": draw + 1,
                "subsample_fraction_requested": args.subsample_fraction,
                "seed_base": args.seed,
                "retained_module_ids": json.dumps(d["module"][idx].tolist()),
                "n_full": n,
                "n_retained": len(idx),
                "active_views_full": len(full["phi_keys"]),
                "active_views_subsample": len(subfull["phi_keys"]),
                "dominant_view_agreement": float(np.mean(agreement)),
                "score_rank_spearman_retained_modules": safe_spearman(full["s"][idx], subfull["s"]),
            }
        )

    if not draw_rows:
        return draw_rows, None
    vals = np.asarray([r["dominant_view_agreement"] for r in draw_rows], dtype=float)
    score_corr = np.asarray([r["score_rank_spearman_retained_modules"] for r in draw_rows], dtype=float)
    summary = {
        "dataset": d["dataset"],
        "project": d["project"],
        "draws_completed": len(draw_rows),
        "subsample_fraction_requested": args.subsample_fraction,
        "dominant_view_agreement_mean": float(np.nanmean(vals)),
        "dominant_view_agreement_std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "dominant_view_agreement_min": float(np.nanmin(vals)),
        "score_rank_spearman_mean": float(np.nanmean(score_corr)),
    }
    return draw_rows, summary


def rq4_project_inference(project_df: pd.DataFrame) -> pd.DataFrame:
    if project_df.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    faith = pd.to_numeric(project_df["faithfulness_spearman_attr_vs_actual_rank_effect"], errors="coerce").dropna().to_numpy(float)
    if len(faith):
        try:
            p_faith = float(wilcoxon(faith, np.zeros_like(faith), alternative="two-sided").pvalue) if not np.all(np.abs(faith) <= EPS) else 1.0
        except Exception:
            p_faith = np.nan
        rows.append(
            {
                "test": "faithfulness_spearman_vs_zero",
                "n_projects": len(faith),
                "value_1_mean": float(np.mean(faith)),
                "value_2_mean": 0.0,
                "mean_difference": float(np.mean(faith)),
                "wilcoxon_p": p_faith,
                "a12": np.nan,
                "effect_magnitude": "NA",
            }
        )

    dom = pd.to_numeric(project_df["dominant_view_mean_rank_drop"], errors="coerce").to_numpy(float)
    nondom = pd.to_numeric(project_df["nondominant_views_mean_rank_drop"], errors="coerce").to_numpy(float)
    mask = np.isfinite(dom) & np.isfinite(nondom)
    dom = dom[mask]
    nondom = nondom[mask]
    if len(dom):
        a12 = vargha_delaney_a12(dom, nondom)
        rows.append(
            {
                "test": "dominant_vs_mean_nondominant_rank_drop",
                "n_projects": len(dom),
                "value_1_mean": float(np.mean(dom)),
                "value_2_mean": float(np.mean(nondom)),
                "mean_difference": float(np.mean(dom - nondom)),
                "wilcoxon_p": safe_wilcoxon(dom, nondom),
                "a12": a12,
                "effect_magnitude": effect_magnitude(a12),
            }
        )
    return pd.DataFrame(rows)


def dominant_view_repository_summary(module_df: pd.DataFrame) -> pd.DataFrame:
    if module_df.empty or "correctly_flagged_defective_evaluation_only" not in module_df:
        return pd.DataFrame()
    tp = module_df[module_df["correctly_flagged_defective_evaluation_only"] == 1].copy()
    if tp.empty:
        return pd.DataFrame()
    counts = tp.groupby(["dataset", "dominant_view", "dominant_view_short"], dropna=False).size().reset_index(name="count")
    totals = counts.groupby("dataset")["count"].transform("sum")
    counts["proportion_within_correctly_flagged_defective"] = counts["count"] / totals
    return counts

# -----------------------------------------------------------------------------
# 19. Output tables and Excel workbooks
# -----------------------------------------------------------------------------
def numeric_summary(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    num = [c for c in df.columns if c not in group_cols and pd.api.types.is_numeric_dtype(df[c])]
    if not num:
        return df[group_cols].drop_duplicates().reset_index(drop=True) if group_cols else pd.DataFrame({"n_rows": [len(df)]})
    if not group_cols:
        row: Dict[str, Any] = {"n_rows": len(df)}
        for c in num:
            vals = pd.to_numeric(df[c], errors="coerce")
            row[f"{c}_mean"] = float(vals.mean())
            row[f"{c}_median"] = float(vals.median())
            row[f"{c}_std"] = float(vals.std())
        return pd.DataFrame([row])
    agg = df.groupby(group_cols, dropna=False)[num].agg(["mean", "median", "std"]).reset_index()
    agg.columns = ["_".join([str(x) for x in col if str(x) != ""]).strip("_") for col in agg.columns]
    return agg


def clean_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame({"status": ["no rows"]})
    out = df.copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].apply(lambda x: json.dumps(x, default=jsonable) if isinstance(x, (dict, list, tuple)) else x)
    return out


def style_workbook(path: Path) -> None:
    try:
        from openpyxl import load_workbook
        wb = load_workbook(path)
        for ws in wb.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)
            # conservative widths; avoids extremely wide JSON/metric cells
            for col_cells in ws.iter_cols(min_row=1, max_row=min(ws.max_row, 200)):
                letter = col_cells[0].column_letter
                mx = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells)
                ws.column_dimensions[letter].width = min(max(mx + 2, 10), 35)
        wb.save(path)
    except Exception as exc:
        logging.warning("Excel styling skipped for %s: %s", path.name, exc)


def write_excel(path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        used = set()
        for name, df in sheets.items():
            base = re.sub(r"[\\/*?:\[\]]", "_", str(name))[:31] or "Sheet"
            sheet = base
            k = 2
            while sheet in used:
                suffix = f"_{k}"
                sheet = (base[:31-len(suffix)] + suffix)
                k += 1
            used.add(sheet)
            clean_for_excel(df).to_excel(writer, sheet_name=sheet, index=False)
    style_workbook(path)


def runtime_scaling_table(runtime_df: pd.DataFrame) -> pd.DataFrame:
    if runtime_df.empty or len(runtime_df) < 3:
        return pd.DataFrame()
    rows = []
    y = np.log(np.maximum(runtime_df["mursa_total_sec"].to_numpy(float), 1e-9))
    predictors = {
        "n_modules": runtime_df["n_modules"].to_numpy(float),
        "n_metrics": runtime_df["n_metrics"].to_numpy(float),
        "complexity_proxy_sum_n2dm": runtime_df["complexity_proxy_sum_n2dm"].to_numpy(float),
    }
    for name, xraw in predictors.items():
        x = np.log(np.maximum(xraw, 1.0))
        X = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, EPS)
        rows.append({"predictor": name, "log_log_slope": float(coef[1]), "intercept": float(coef[0]), "r_squared": r2})
    return pd.DataFrame(rows)


def rq_readme() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["RQ1", "How effective is MURSA compared with existing unsupervised defect prediction methods?", "Exports MURSA ROC-AUC and MCC for the finalized external baseline comparison."],
            ["RQ2", "How do MURSA's directional evidence, semantic risk views, dependence-aware cross-view coupling, and graph refinement contribute to predictive performance?", "Controlled ablations plus repeated matched-size random partitions, followed by project-level Friedman, Wilcoxon-Holm, and A12 analysis."],
            ["RQ3", "How robust is MURSA to parameter settings, software-risk view availability, and metric-risk orientation misspecification?", "k and beta sensitivity, all nonempty subsets of active views for each project, repeated 10% and 20% orientation reversals, threshold diagnostics, and descriptive runtime evidence."],
            ["RQ4", "Are MURSA's view-level risk attributions faithful and stable?", "Leave-one-view-out behavioral faithfulness, dominant-view effect, repeated 90% module subsampling, and repository-level dominant-view descriptions."],
        ],
        columns=["RQ", "question", "implementation"],
    )


# -----------------------------------------------------------------------------
# 17. Per-project export helpers
# -----------------------------------------------------------------------------
def full_project_row(d: Dict[str, Any], full: Dict[str, Any], metrics: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "dataset": d["dataset"],
        "project": d["project"],
        "path": d["path"],
        "method": "MURSA",
        "n_modules": len(d["y"]),
        "n_metrics": d["X"].shape[1],
        "n_defective": int(np.sum(d["y"])),
        "defect_rate_evaluation_only": float(np.mean(d["y"])),
        "active_view_count": len(full["phi_keys"]),
        "active_views": ",".join(full["phi_keys"]),
        "k": full["k"],
        "beta": full["beta"],
        "otsu_threshold": full["tau"],
        "predicted_risk_proportion": full["threshold_info"]["predicted_risk_proportion"],
        "threshold_degenerate_fallback": full["threshold_info"]["threshold_degenerate_fallback"],
        "base_attribution_max_error": full["base_attribution_max_error"],
        "refined_attribution_max_error": full["refined_attribution_max_error"],
        "refinement_iterations": full["refinement_iterations"],
        "refinement_final_residual": full["refinement_final_residual"],
    }
    row.update(metrics)
    row.update(full["timing"])
    for v in full["phi_keys"]:
        sh = VIEW_SHORT[v]
        row[f"{sh}_mean_r"] = float(np.mean(full["r_by_view"][v]))
        row[f"{sh}_risk_metric_count"] = len(full["view_evidence"][v]["risk_indices"])
        row[f"{sh}_graph_metric_count"] = len(full["view_evidence"][v]["graph_indices"])
    return row


def project_manifest_row(d: Dict[str, Any], load_sec: float) -> Dict[str, Any]:
    return {
        "dataset": d["dataset"],
        "project": d["project"],
        "path": d["path"],
        "n_modules": len(d["y"]),
        "n_metrics": d["X"].shape[1],
        "n_defective": int(np.sum(d["y"])),
        "defect_rate_evaluation_only": float(np.mean(d["y"])),
        "label_column_evaluation_only": d["label"],
        "active_view_count": len(d["views"]),
        "active_views": ",".join([v for v in VIEW_ORDER if v in d["views"]]),
        "load_preprocess_sec": float(load_sec),
        "dropped_identifier_or_leakage_columns": json.dumps(d["dropped_leakage_columns"]),
        "retained_metrics": json.dumps(d["names"]),
    }


def module_score_frame(d: Dict[str, Any], full: Dict[str, Any]) -> pd.DataFrame:
    n = len(d["y"])
    dominant_idx = np.argmax(full["phi_refined"], axis=1)
    dominant_view = np.asarray([full["phi_keys"][j] for j in dominant_idx], dtype=object)
    dominant_short = np.asarray([VIEW_SHORT[v] for v in dominant_view], dtype=object)
    data: Dict[str, Any] = {
        "dataset": np.repeat(d["dataset"], n),
        "project": np.repeat(d["project"], n),
        "module_id": d["module"],
        "true_label_evaluation_only": d["y"],
        "risk_score_s": full["s"],
        "binary_prediction": full["pred"],
        "correctly_flagged_defective_evaluation_only": ((d["y"] == 1) & (full["pred"] == 1)).astype(int),
        "otsu_threshold": np.repeat(full["tau"], n),
        "direct_multiview_c": full["coupling"]["c"],
        "mean_pair_reinforcement_Jbar": full["coupling"]["Jbar"],
        "base_risk_b": full["coupling"]["b"],
        "dominant_view": dominant_view,
        "dominant_view_short": dominant_short,
    }
    for idx, v in enumerate(full["phi_keys"]):
        sh = VIEW_SHORT[v]
        data[f"{sh}_view_score_r"] = full["r_by_view"][v]
        data[f"{sh}_local_phi"] = full["phi"][:, idx]
        data[f"{sh}_refined_phi"] = full["phi_refined"][:, idx]
    for (m, l), info in full["coupling"]["pairs"].items():
        data[f"J_{VIEW_SHORT[m]}_{VIEW_SHORT[l]}"] = info["J"]
    return pd.DataFrame(data)


def mapping_frame(d: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for r in d["mapping_rows"]:
        rr = dict(r)
        rr.update({"dataset": d["dataset"], "project": d["project"]})
        rows.append(rr)
    return pd.DataFrame(rows)


def save_project_module_csv(out: Path, d: Dict[str, Any], module_df: pd.DataFrame) -> None:
    p = out / "module_scores"
    p.mkdir(parents=True, exist_ok=True)
    module_df.to_csv(p / f"{clean_name(d['dataset'])}__{clean_name(d['project'])}__MURSA.csv", index=False)


def checkpoint_csv(out: Path, tables: Dict[str, List[Dict[str, Any]]]) -> None:
    raw = out / "raw_csv"
    raw.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if rows:
            pd.DataFrame(rows).to_csv(raw / f"{name}.csv", index=False)

# -----------------------------------------------------------------------------
# 18. Main runner
# -----------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    script_t0 = time.perf_counter()
    root = Path(args.root).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    for sub in ["logs", "raw_csv", "module_scores", "excel"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    setup_logger(out)

    config = vars(args).copy()
    config["resolved_root"] = str(root)
    config["resolved_out"] = str(out)
    with open(out / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=jsonable)

    if not (0.0 <= args.beta < 1.0):
        raise ValueError("beta must satisfy 0 <= beta < 1")
    if args.tol <= 0 or args.max_iter < 1:
        raise ValueError("tol must be positive and max_iter must be >= 1")
    if not (0.0 < args.subsample_fraction < 1.0):
        raise ValueError("subsample_fraction must satisfy 0 < fraction < 1")
    for name in ["random_partition_draws", "orientation_draws", "stability_draws"]:
        if getattr(args, name) < 0:
            raise ValueError(f"{name} must be nonnegative")

    files = [p for p in discover_projects(root) if out not in p.parents]
    allowed = {x.strip().lower() for x in args.datasets.split(",") if x.strip()}
    if allowed and "all" not in allowed:
        files = [p for p in files if dataset_of(p) in allowed]
    if args.max_projects > 0:
        files = files[: args.max_projects]
    logging.info("Found %d candidate project files under %s", len(files), root)
    if not files:
        raise FileNotFoundError(f"No supported dataset files found under {root}")

    full_rows: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []
    mapping_rows: List[Dict[str, Any]] = []

    rq2_rows: List[Dict[str, Any]] = []
    rq2_random_rows: List[Dict[str, Any]] = []

    rq3_parameter_rows: List[Dict[str, Any]] = []
    rq3_availability_rows: List[Dict[str, Any]] = []
    rq3_orientation_draw_rows: List[Dict[str, Any]] = []
    rq3_orientation_aggregate_rows: List[Dict[str, Any]] = []
    rq3_threshold_rows: List[Dict[str, Any]] = []
    rq3_runtime_rows: List[Dict[str, Any]] = []

    rq4_module_view_rows: List[Dict[str, Any]] = []
    rq4_project_rows: List[Dict[str, Any]] = []
    rq4_stability_draw_rows: List[Dict[str, Any]] = []
    rq4_stability_project_rows: List[Dict[str, Any]] = []

    skipped_rows: List[Dict[str, Any]] = []
    module_frames: List[pd.DataFrame] = []

    for project_no, path in enumerate(files, 1):
        project_t0 = time.perf_counter()
        try:
            load_t0 = time.perf_counter()
            d = make_project(path)
            load_sec = time.perf_counter() - load_t0
            if d is None:
                skipped_rows.append({"path": str(path), "dataset": dataset_of(path), "reason": "preprocessing_or_view_construction_failed"})
                logging.warning("[%d/%d] Skipping %s", project_no, len(files), path)
                continue

            logging.info(
                "[%d/%d] %s/%s | n=%d d=%d active_views=%s",
                project_no,
                len(files),
                d["dataset"],
                d["project"],
                len(d["y"]),
                d["X"].shape[1],
                ",".join([VIEW_SHORT[v] for v in d["views"]]),
            )

            full = mursa_predict(
                d,
                k=None,
                beta=args.beta,
                tol=args.tol,
                max_iter=args.max_iter,
                chunk_size=args.distance_chunk_size,
            )
            metrics = evaluate_score_variant(d, full["s"])

            if full["base_attribution_max_error"] > args.attribution_assert_tol:
                raise AssertionError(
                    f"Base attribution decomposition error {full['base_attribution_max_error']:.3e} exceeds tolerance"
                )
            if full["refined_attribution_max_error"] > args.attribution_assert_tol:
                raise AssertionError(
                    f"Refined attribution decomposition error {full['refined_attribution_max_error']:.3e} exceeds tolerance"
                )

            full_rows.append(full_project_row(d, full, metrics))
            manifest_rows.append(project_manifest_row(d, load_sec))
            mapping_rows.extend(mapping_frame(d).to_dict("records"))

            module_df = module_score_frame(d, full)
            module_frames.append(module_df)
            if args.save_scores:
                save_project_module_csv(out, d, module_df)

            if args.run_rq2:
                rows, random_rows = run_rq2_ablation(d, full, args)
                rq2_rows.extend(rows)
                rq2_random_rows.extend(random_rows)

            if args.run_rq3:
                rq3_parameter_rows.extend(run_rq3_parameter_sensitivity(d, full, args))
                rq3_availability_rows.extend(run_rq3_view_availability(d, full, args))
                odraws, oagg = run_rq3_orientation_stress(d, full, args)
                rq3_orientation_draw_rows.extend(odraws)
                rq3_orientation_aggregate_rows.extend(oagg)
                rq3_threshold_rows.append(run_rq3_threshold(d, full, metrics))
                rq3_runtime_rows.append(run_rq3_runtime(d, full, load_sec))

            if args.run_rq4:
                mv_rows, project_row = run_rq4_faithfulness(d, full, args)
                rq4_module_view_rows.extend(mv_rows)
                if project_row is not None:
                    rq4_project_rows.append(project_row)
                sdraws, ssummary = run_rq4_stability(d, full, args)
                rq4_stability_draw_rows.extend(sdraws)
                if ssummary is not None:
                    rq4_stability_project_rows.append(ssummary)

            logging.info(
                "Completed %s/%s | ROC-AUC=%.4f MCC=%.4f | %.2fs",
                d["dataset"],
                d["project"],
                metrics["roc_auc"],
                metrics["mcc"],
                time.perf_counter() - project_t0,
            )

            checkpoint_csv(
                out,
                {
                    "Full_MURSA_Results": full_rows,
                    "Project_Manifest": manifest_rows,
                    "View_Mapping": mapping_rows,
                    "RQ2_Ablation": rq2_rows,
                    "RQ2_RandomPartitionDraws": rq2_random_rows,
                    "RQ3_ParameterSensitivity": rq3_parameter_rows,
                    "RQ3_ViewAvailability": rq3_availability_rows,
                    "RQ3_OrientationDraws": rq3_orientation_draw_rows,
                    "RQ3_OrientationProject": rq3_orientation_aggregate_rows,
                    "RQ3_Threshold": rq3_threshold_rows,
                    "RQ3_Runtime": rq3_runtime_rows,
                    "RQ4_ModuleViewFaithfulness": rq4_module_view_rows,
                    "RQ4_ProjectFaithfulness": rq4_project_rows,
                    "RQ4_StabilityDraws": rq4_stability_draw_rows,
                    "RQ4_StabilityProject": rq4_stability_project_rows,
                    "Skipped": skipped_rows,
                },
            )

        except Exception as exc:
            logging.exception("Project failed: %s", path)
            skipped_rows.append({"path": str(path), "dataset": dataset_of(path), "reason": repr(exc)})
            checkpoint_csv(out, {"Skipped": skipped_rows})

    full_df = pd.DataFrame(full_rows)
    manifest_df = pd.DataFrame(manifest_rows)
    mapping_df = pd.DataFrame(mapping_rows)
    rq2_df = pd.DataFrame(rq2_rows)
    rq2_random_df = pd.DataFrame(rq2_random_rows)
    rq3_param_df = pd.DataFrame(rq3_parameter_rows)
    rq3_avail_df = pd.DataFrame(rq3_availability_rows)
    rq3_odraw_df = pd.DataFrame(rq3_orientation_draw_rows)
    rq3_oagg_df = pd.DataFrame(rq3_orientation_aggregate_rows)
    rq3_threshold_df = pd.DataFrame(rq3_threshold_rows)
    rq3_runtime_df = pd.DataFrame(rq3_runtime_rows)
    rq4_mv_df = pd.DataFrame(rq4_module_view_rows)
    rq4_project_df = pd.DataFrame(rq4_project_rows)
    rq4_sdraw_df = pd.DataFrame(rq4_stability_draw_rows)
    rq4_sproject_df = pd.DataFrame(rq4_stability_project_rows)
    skipped_df = pd.DataFrame(skipped_rows)
    module_df_all = pd.concat(module_frames, ignore_index=True) if module_frames else pd.DataFrame()

    if full_df.empty:
        raise RuntimeError("No project completed successfully. Check logs/run.log and skipped results.")

    full_summary = numeric_summary(full_df, ["method"])

    rq2_summary = numeric_summary(rq2_df, ["variant", "role"]) if not rq2_df.empty else pd.DataFrame()
    rq2_friedman, rq2_pairwise = paired_variant_statistics(rq2_df, "variant", "MURSA") if not rq2_df.empty else (pd.DataFrame(), pd.DataFrame())

    rq3_param_summary = numeric_summary(rq3_param_df, ["parameter", "value_label", "is_default"]) if not rq3_param_df.empty else pd.DataFrame()
    rq3_avail_subset_summary = numeric_summary(rq3_avail_df, ["view_subset_short", "view_count"]) if not rq3_avail_df.empty else pd.DataFrame()
    rq3_avail_count_summary = numeric_summary(rq3_avail_df, ["view_count"]) if not rq3_avail_df.empty else pd.DataFrame()
    rq3_orientation_summary = numeric_summary(rq3_oagg_df, ["requested_flip_fraction"]) if not rq3_oagg_df.empty else pd.DataFrame()
    rq3_threshold_summary = numeric_summary(rq3_threshold_df, []) if not rq3_threshold_df.empty else pd.DataFrame()
    rq3_runtime_scaling = runtime_scaling_table(rq3_runtime_df)

    rq4_inference = rq4_project_inference(rq4_project_df)
    rq4_faith_summary = numeric_summary(rq4_project_df, []) if not rq4_project_df.empty else pd.DataFrame()
    rq4_stability_summary = numeric_summary(rq4_sproject_df, []) if not rq4_sproject_df.empty else pd.DataFrame()
    rq4_dominant_repository = dominant_view_repository_summary(module_df_all)

    final_tables = {
        "Full_MURSA_Results": full_df,
        "Project_Manifest": manifest_df,
        "View_Mapping": mapping_df,
        "RQ2_Ablation": rq2_df,
        "RQ2_RandomPartitionDraws": rq2_random_df,
        "RQ2_Friedman": rq2_friedman,
        "RQ2_PairwiseStats": rq2_pairwise,
        "RQ3_ParameterSensitivity": rq3_param_df,
        "RQ3_ViewAvailability": rq3_avail_df,
        "RQ3_OrientationDraws": rq3_odraw_df,
        "RQ3_OrientationProject": rq3_oagg_df,
        "RQ3_Threshold": rq3_threshold_df,
        "RQ3_Runtime": rq3_runtime_df,
        "RQ4_ModuleViewFaithfulness": rq4_mv_df,
        "RQ4_ProjectFaithfulness": rq4_project_df,
        "RQ4_Inference": rq4_inference,
        "RQ4_StabilityDraws": rq4_sdraw_df,
        "RQ4_StabilityProject": rq4_sproject_df,
        "RQ4_DominantRepository": rq4_dominant_repository,
        "Skipped": skipped_df,
    }
    for name, df in final_tables.items():
        if not df.empty:
            df.to_csv(out / "raw_csv" / f"{name}.csv", index=False)
    if not module_df_all.empty:
        module_df_all.to_csv(out / "raw_csv" / "All_Module_Scores.csv", index=False)

    readme_df = rq_readme()
    config_df = pd.DataFrame(
        [{"setting": k, "value": json.dumps(v, default=jsonable) if isinstance(v, (dict, list, tuple)) else v} for k, v in config.items()]
    )

    excel_dir = out / "excel"
    write_excel(
        excel_dir / "01_Full_MURSA_Results.xlsx",
        {
            "ProjectResults": full_df,
            "Summary": full_summary,
            "ModuleScores": module_df_all,
            "ViewMapping": mapping_df,
            "Manifest": manifest_df,
            "Config": config_df,
        },
    )
    write_excel(
        excel_dir / "02_RQ1_MURSA_for_Final_Comparison.xlsx",
        {
            "MURSA_ProjectResults": full_df,
            "MURSA_Summary": full_summary,
            "README": readme_df.iloc[[0]],
        },
    )
    if args.run_rq2:
        write_excel(
            excel_dir / "03_RQ2_Component_Validity.xlsx",
            {
                "ProjectVariants": rq2_df,
                "VariantSummary": rq2_summary,
                "RandomPartitionDraws": rq2_random_df,
                "Friedman": rq2_friedman,
                "PairwiseStats": rq2_pairwise,
                "README": readme_df.iloc[[1]],
            },
        )
    if args.run_rq3:
        write_excel(
            excel_dir / "04_RQ3_Robustness.xlsx",
            {
                "ParameterResults": rq3_param_df,
                "ParameterSummary": rq3_param_summary,
                "ViewAvailability": rq3_avail_df,
                "ViewSubsetSummary": rq3_avail_subset_summary,
                "ViewCountSummary": rq3_avail_count_summary,
                "OrientationDraws": rq3_odraw_df,
                "OrientationProject": rq3_oagg_df,
                "OrientationSummary": rq3_orientation_summary,
                "ThresholdBehavior": rq3_threshold_df,
                "ThresholdSummary": rq3_threshold_summary,
                "Runtime": rq3_runtime_df,
                "RuntimeScaling": rq3_runtime_scaling,
                "README": readme_df.iloc[[2]],
            },
        )
    if args.run_rq4:
        write_excel(
            excel_dir / "05_RQ4_Attribution_Validity.xlsx",
            {
                "ModuleViewEffects": rq4_mv_df,
                "ProjectFaithfulness": rq4_project_df,
                "FaithSummary": rq4_faith_summary,
                "Inference": rq4_inference,
                "StabilityDraws": rq4_sdraw_df,
                "StabilityProject": rq4_sproject_df,
                "StabilitySummary": rq4_stability_summary,
                "DominantByRepository": rq4_dominant_repository,
                "README": readme_df.iloc[[3]],
            },
        )

    master_sheets = {
        "README": readme_df,
        "Full_MURSA": full_df,
        "Full_Summary": full_summary,
        "RQ1_MURSA": full_df,
        "RQ2_Ablation": rq2_df,
        "RQ2_Random": rq2_random_df,
        "RQ2_Friedman": rq2_friedman,
        "RQ2_Pairwise": rq2_pairwise,
        "RQ3_Parameters": rq3_param_df,
        "RQ3_ViewAvailability": rq3_avail_df,
        "RQ3_OrientationProject": rq3_oagg_df,
        "RQ3_Threshold": rq3_threshold_df,
        "RQ3_Runtime": rq3_runtime_df,
        "RQ4_ProjectFaith": rq4_project_df,
        "RQ4_Inference": rq4_inference,
        "RQ4_StabilityProject": rq4_sproject_df,
        "RQ4_DominantRepo": rq4_dominant_repository,
        "View_Mapping": mapping_df,
        "Project_Manifest": manifest_df,
        "Module_Scores": module_df_all,
        "Config": config_df,
        "Skipped": skipped_df,
    }
    write_excel(excel_dir / "MURSA_All_Final_RQ_Results.xlsx", master_sheets)

    total_sec = time.perf_counter() - script_t0
    with open(out / "total_runtime.txt", "w", encoding="utf-8") as f:
        f.write(f"total_runtime_sec={total_sec:.6f}\n")
        f.write(f"total_runtime_min={total_sec/60.0:.6f}\n")
        f.write(f"successful_projects={len(full_df)}\n")
        f.write(f"skipped_projects={len(skipped_df)}\n")

    logging.info("All finalized RQ analyses completed. Master workbook: %s", excel_dir / "MURSA_All_Final_RQ_Results.xlsx")
    logging.info("Total runtime %.2f sec (%.2f min)", total_sec, total_sec / 60.0)
    if skipped_rows:
        raise RuntimeError(f"{len(skipped_rows)} projects skipped or failed. See logs and Skipped output.")


# -----------------------------------------------------------------------------
# 19. Command-line interface
# -----------------------------------------------------------------------------
def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Single-click finalized MURSA RQ1-RQ4 experimental runner")
    ap.add_argument("--root", default=r"Datasets", help="Dataset root")
    ap.add_argument("--out", default=r"Results/Fresh", help="Output directory")
    ap.add_argument("--datasets", default="jira,relink,promise,aeeem", help="Comma-separated datasets")
    ap.add_argument("--max_projects", type=int, default=0, help="0 = all projects")
    ap.add_argument("--save_scores", type=int, default=1, choices=[0, 1])

    # Finalized fixed MURSA parameter.
    ap.add_argument("--beta", type=float, default=0.5)

    # Numerical implementation settings.
    ap.add_argument("--tol", type=float, default=1e-10, help="Fixed-point convergence tolerance")
    ap.add_argument("--max_iter", type=int, default=1000)
    ap.add_argument("--distance_chunk_size", type=int, default=256, help="Chunk size for exact all-ties graph distances")
    ap.add_argument("--attribution_assert_tol", type=float, default=1e-7)

    # Reproducible repeated analyses. These do not tune MURSA.
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--random_partition_draws", type=int, default=30)
    ap.add_argument("--orientation_draws", type=int, default=30)
    ap.add_argument("--stability_draws", type=int, default=30)
    ap.add_argument("--subsample_fraction", type=float, default=0.90)

    # Debugging switches. All finalized analyses run by default.
    ap.add_argument("--run_rq2", type=int, default=1, choices=[0, 1])
    ap.add_argument("--run_rq3", type=int, default=1, choices=[0, 1])
    ap.add_argument("--run_rq4", type=int, default=1, choices=[0, 1])
    return ap.parse_args()


if __name__ == "__main__":
    run(parse())
