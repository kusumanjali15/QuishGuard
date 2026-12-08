"""Training recipe of the Tier-1 (L0) lexical LightGBM model.

Leakage rules (the reason strict numbers are lower than published ones):

- **Domain-grouped splits.** Every row of a registered domain is on the same
  side of every split (outer CV folds, inner early-stopping split), so the model
  never gets credit for recognising a website it has already seen.
- **Per-domain cap** (training rows only, seeded): at most ``DOMAIN_CAP`` rows per
  (registered domain, label), so a few huge domains do not dominate.
- **Stratum class weights**: inside each ``has_path`` stratum the two classes
  carry equal total weight, so "has a path" alone cannot separate the classes.
- No TLD, no format traits, no source column as features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from quishguard.features.lexical import MAIN_FEATURES

SEED = 1
DOMAIN_CAP = 100
INNER_VAL_FRACTION = 0.15
EARLY_STOPPING_ROUNDS = 50
MAX_TREES = 1000
N_FOLDS = 5

LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,
    "deterministic": True,
    "force_row_wise": True,
}
TUNED_KEYS = (
    "learning_rate",
    "num_leaves",
    "min_child_samples",
    "feature_fraction",
    "bagging_fraction",
    "lambda_l1",
    "lambda_l2",
)

FloatArr = npt.NDArray[np.float64]
BoolArr = npt.NDArray[np.bool_]


def cap_per_group(keys: pd.Series, cap: int, seed: int = SEED) -> BoolArr:
    """Keep at most ``cap`` rows per key, chosen at random with ``seed``."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    shuffled = pd.Series(keys.to_numpy()[order])
    rank = shuffled.groupby(shuffled).cumcount().to_numpy()
    keep = np.zeros(len(keys), dtype=bool)
    keep[order[rank < cap]] = True
    return keep


def stratum_class_weights(labels: Any, has_path: Any) -> FloatArr:
    """Weights giving both classes equal total weight inside each ``has_path`` stratum."""
    y = np.asarray(labels).astype(int)
    hp = np.asarray(has_path).astype(bool)
    w = np.ones(len(y), dtype=np.float64)
    n_total = len(y)
    for s in (True, False):
        in_s = hp == s
        n_s = int(in_s.sum())
        for c in (0, 1):
            m = in_s & (y == c)
            k = int(m.sum())
            if k:
                w[m] = (n_s / 2.0) / k
    return w * (n_total / w.sum()) if w.sum() else w


def domain_folds(
    domains: pd.Series, n_folds: int = N_FOLDS, seed: int = SEED
) -> npt.NDArray[np.int64]:
    """Fold id per row; every registered domain in exactly one fold (seeded GroupKFold)."""
    uniq = pd.unique(domains)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    sizes = domains.value_counts()
    # greedy balancing by size, random tie order
    fold_of: dict[Any, int] = {}
    load = np.zeros(n_folds)
    for d in sorted(uniq[perm], key=lambda d: -int(sizes[d])):
        k = int(np.argmin(load))
        fold_of[d] = k
        load[k] += int(sizes[d])
    return np.asarray(domains.map(fold_of).to_numpy(dtype=np.int64), dtype=np.int64)


def inner_split(domains: pd.Series, frac: float = INNER_VAL_FRACTION, seed: int = SEED) -> BoolArr:
    """Validation mask for early stopping: a seeded ``frac`` of the *domains*."""
    uniq = pd.unique(domains)
    rng = np.random.default_rng(seed)
    val = set(rng.choice(uniq, size=max(1, round(frac * len(uniq))), replace=False))
    return np.asarray(domains.isin(val).to_numpy(), dtype=bool)


@dataclass
class LGBMStage1:
    """LightGBM on ``MAIN_FEATURES`` with domain-grouped early stopping."""

    params: dict[str, Any] = field(default_factory=dict)
    seed: int = SEED
    booster: Any = None
    best_iteration: int = 0

    def _matrix(self, rows: pd.DataFrame) -> pd.DataFrame:
        return rows[list(MAIN_FEATURES)].astype(np.float64)

    def fit(self, rows: pd.DataFrame, y: Any, w: Any) -> LGBMStage1:
        import lightgbm as lgb

        p = {**LGBM_PARAMS, **self.params, "seed": self.seed}
        val = inner_split(rows["registered_domain"], seed=self.seed)
        x = self._matrix(rows)
        y = np.asarray(y)
        w = np.asarray(w)
        dtr = lgb.Dataset(x[~val], y[~val], weight=w[~val], free_raw_data=True)
        dva = lgb.Dataset(x[val], y[val], weight=w[val], reference=dtr)
        self.booster = lgb.train(
            p,
            dtr,
            num_boost_round=MAX_TREES,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        self.best_iteration = int(self.booster.best_iteration or MAX_TREES)
        return self

    def predict(self, rows: pd.DataFrame) -> FloatArr:
        if self.booster is None:
            raise RuntimeError("model is not trained")
        if len(rows) == 0:
            return np.zeros(0)
        s = self.booster.predict(self._matrix(rows), num_iteration=self.best_iteration)
        return np.asarray(s, dtype=np.float64)


def fit_l0(
    train: pd.DataFrame, params: dict[str, Any] | None = None, seed: int = SEED
) -> LGBMStage1:
    """Cap per (domain, label), stratum weights, domain-grouped early stopping."""
    keep = cap_per_group(
        train["registered_domain"] + "|" + train["label"].astype(str), DOMAIN_CAP, seed
    )
    tr = train[keep].reset_index(drop=True)
    w = stratum_class_weights(tr["label"], tr["has_path"])
    return LGBMStage1(params=dict(params or {}), seed=seed).fit(tr, tr["label"].to_numpy(), w)


# ---------------------------------------------------------------- thresholds


def threshold_at_fpr(legit_scores: FloatArr, fpr: float) -> float:
    """Smallest score threshold t with share(legit > t) <= fpr (rule: flag if s > t)."""
    s = np.sort(np.asarray(legit_scores, dtype=np.float64))
    if len(s) == 0:
        return float("inf")
    k = int(np.floor(fpr * len(s)))  # how many legit rows may be above t
    return float(s[len(s) - k - 1]) if k < len(s) else float(-np.inf)


def recall_at(scores: FloatArr, labels: Any, thr: float) -> float:
    y = np.asarray(labels).astype(int)
    pos = np.asarray(scores)[y == 1]
    return float((pos > thr).mean()) if len(pos) else float("nan")


# ---------------------------------------------------------------- calibration


def fit_isotonic(scores: FloatArr, labels: Any, n_points: int = 200) -> dict[str, list[float]]:
    """Isotonic calibration stored as interpolation knots (``np.interp`` at run time)."""
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(np.asarray(scores), np.asarray(labels).astype(float))
    xs = np.unique(np.quantile(scores, np.linspace(0, 1, n_points)))
    return {"x": [float(v) for v in xs], "y": [float(v) for v in iso.predict(xs)]}
