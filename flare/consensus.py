"""Blind-consensus anomaly score for the shipped models.

The consensus is the mean percentile rank of an object across the LUNA scorers (energy,
Mahalanobis, kNN, density and hybrid scores) in the anomaly space of the model that classifies
it. The percentile ranks are frozen on known-class objects and the false-alarm thresholds are
set on separate known-class objects (scripts/export_consensus.py), so the score of an alert does
not depend on the other alerts scored with it. The p-values are Mondrian in the number of
detections: an alert is compared only with calibration objects that have a similar number of
detections, because with a single reference the alarm fires far more often on young sources with
many detections than on those with few. On the BTS benchmark the consensus detects more of the
out-of-taxonomy objects than the energy alone at every horizon and at 1%, 5% and 10% false-alarm
rates.

Each model directory ships `consensus.pkl.gz`, whose sha256 is checked against the directory's
manifest before it is unpickled. LUNA (luna-ood >= 0.3) must be installed to read it; without it,
or without the file, `load` returns None and FLARE reports the energy alarm alone.
"""
from __future__ import annotations

import functools
import gzip
import hashlib
import io
import json
import pickle
from pathlib import Path

import numpy as np

FILENAME = "consensus.pkl.gz"


class Consensus:
    def __init__(self, bundle: dict):
        self.pipeline = bundle["pipeline"]
        self.columns = list(bundle["columns"])
        self.median = np.asarray(bundle["median"], dtype=float)
        self.iqr = np.asarray(bundle["iqr"], dtype=float)
        self.fars = tuple(float(a) for a in bundle["fars"])
        self.note = bundle.get("note", "")
        m = bundle.get("mondrian")
        self.edges = None if m is None else np.asarray(m["edges"], dtype=float)
        self.ndet_feature = None if m is None else m["feature"]
        self.cal_scores = None if m is None else [np.sort(np.asarray(s, dtype=float)) for s in m["cal_scores"]]

    def embed(self, X) -> np.ndarray:
        """The training-time embedding: median-imputed, IQR-scaled, clipped AD-space features."""
        v = X.reindex(columns=self.columns).to_numpy(dtype=float)
        v = np.where(np.isnan(v), self.median, v)
        v = np.clip((v - self.median) / self.iqr, -10, 10)
        return np.nan_to_num(v, nan=0.0).astype(np.float32)

    def score(self, X, booster) -> list[dict]:
        """Consensus, its conformal p-value and the alarm at every rate, per row of X.

        `booster` is the AD-space LightGBM booster the model uses (its logits feed the
        uncertainty scorers), the same one that gives the energy.
        """
        logits = booster.predict(X.reindex(columns=booster.feature_name()), raw_score=True)
        out = self.pipeline.predict(dict(embeddings=self.embed(X), logits=logits))
        s, p = out["ensemble_score"], out["p_value"].astype(float)
        group = [None] * len(s)
        if self.edges is not None and self.ndet_feature in X:
            n = X[self.ndet_feature].to_numpy(dtype=float)
            for i in np.flatnonzero(np.isfinite(n)):
                k = int(np.searchsorted(self.edges, n[i], side="left"))
                cal = self.cal_scores[k]
                p[i] = (1.0 + len(cal) - np.searchsorted(cal, s[i], side="left")) / (len(cal) + 1.0)
                group[i] = k
        scores = out.get("scores") or {}
        return [dict(consensus=float(s[i]), p_value=float(p[i]),
                     alarms={a: bool(p[i] <= a) for a in self.fars}, ndet_group=group[i],
                     scores={m: float(v[i]) for m, v in scores.items()})
                for i in range(len(s))]


@functools.lru_cache(maxsize=1)
def _tree_compat_spec():
    """Detect scikit-learn >= 1.10 categorical Tree layout changes for 1.8-written pickles."""
    from sklearn.tree import ExtraTreeRegressor
    from sklearn.tree._classes import BaseDecisionTree
    from sklearn.tree._tree import Tree

    probe = ExtraTreeRegressor(max_depth=1, random_state=0).fit([[0.0], [1.0]], [0.0, 1.0])
    reduce_args, reduce_state = probe.tree_.__reduce__()[1:3]
    if len(reduce_args) == 3:
        return None
    node_dtype = reduce_state["nodes"].dtype
    est_defaults = {
        k: getattr(probe, k)
        for k in ("categorical_features", "is_categorical_", "_categorical_encoder", "_preprocessor", "_categorical_counts")
        if hasattr(probe, k)
    }

    class _CompatTree(Tree):
        def __new__(cls, n_features, n_classes, n_outputs, n_categories=None):
            if n_categories is None:
                n_categories = np.full(n_features, -1, dtype=np.intp)
            return super().__new__(cls, n_features, n_classes, n_outputs, n_categories)

        def __setstate__(self, state):
            nodes = state["nodes"]
            if nodes.dtype != node_dtype:
                upgraded = np.zeros(nodes.shape, dtype=node_dtype)
                for field in nodes.dtype.names or ():
                    if field in (upgraded.dtype.names or ()):
                        upgraded[field] = nodes[field]
                if "split_kind" in (upgraded.dtype.names or ()) and "split_kind" not in (nodes.dtype.names or ()):
                    upgraded["split_kind"] = np.where(nodes["left_child"] == -1, -1, 0)
                state = {**state, "nodes": upgraded}
            super().__setstate__(state)

    return Tree, BaseDecisionTree, _CompatTree, est_defaults


def _unpickle_bundle(data: bytes) -> dict:
    spec = _tree_compat_spec()
    if spec is None:
        return pickle.loads(data)
    Tree, BaseDecisionTree, compat_tree_cls, est_defaults = spec

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "sklearn.tree._tree" and name == "Tree":
                return compat_tree_cls
            return super().find_class(module, name)

    bundle = _Unpickler(io.BytesIO(data)).load()
    seen: set[int] = set()
    stack = [bundle]
    while stack:
        obj = stack.pop()
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        if isinstance(obj, BaseDecisionTree):
            for k, v in est_defaults.items():
                if not hasattr(obj, k):
                    setattr(obj, k, v)
            if type(getattr(obj, "tree_", None)) is not Tree and hasattr(obj, "tree_"):
                obj.tree_ = pickle.loads(pickle.dumps(obj.tree_))
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set)):
            stack.extend(obj)
        elif hasattr(obj, "__dict__"):
            stack.append(obj.__dict__)
    return bundle


def load(directory: str | Path) -> Consensus | None:
    """The consensus shipped in a model directory, or None when absent or LUNA is missing."""
    directory = Path(directory)
    path = directory / FILENAME
    if not path.exists():
        return None
    try:
        import luna  # the pickle holds a luna.LUNAPipeline
    except ImportError:
        return None
    try:
        from packaging.version import parse as _vparse
        if _vparse(str(getattr(luna, "__version__", "0.0"))) < _vparse("0.3"):
            return None
    except Exception:
        import re
        nums = [int(x) for x in re.findall(r"\d+", str(getattr(luna, "__version__", "0.0")))[:2]]
        if tuple(nums) < (0, 3):
            return None     # p-values and multi-rate flags arrived in luna-ood 0.3
    raw = path.read_bytes()
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get(FILENAME) != hashlib.sha256(raw).hexdigest():
        raise ValueError(f"{path}: sha256 does not match {directory / 'manifest.json'}")
    # The pickles were written with scikit-learn 1.8; later versions warn on every estimator when
    # unpickling (and 1.10+ added categorical fields to Tree / BaseDecisionTree), although the
    # consensus and its p-values are identical across 1.8, 1.9 and 1.10+.
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
        return Consensus(_unpickle_bundle(gzip.decompress(raw)))
