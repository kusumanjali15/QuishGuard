"""Train, evaluate-score and ship the Tier-1 (L0) lexical LightGBM model.

    python scripts/train_l0.py [--tune 20]

1. Data: ``data/open/urls_labeled.csv``. **Holdout** = Mendeley rows with a path;
   the **evaluation pool** = every non-Mendeley row (no Mendeley row is ever trained
   on for the strict numbers, so the holdout is source- and mostly domain-disjoint).
2. Folds: 5 domain-grouped folds over the pool (``model.stage1.domain_folds``).
3. Optional light tuning (``--tune N`` seeded random configs), scored on the pool
   CV only (mean recall at 1% FPR, per-stratum thresholds); the holdout is untouched.
4. Out-of-fold (OOF) scores for the pool; a pool-trained model scores the holdout
   and the Taiwan sets; leave-Common-Crawl-out scores for the legitimate CC rows.
5. Shipped thresholds per ``has_path`` stratum from the OOF legitimate scores:
   ``suspicious`` = 1% FPR, ``malicious`` = 0.1% FPR. Isotonic calibration on OOF.
6. The shipped model is retrained on **all** rows (pool + Mendeley) with the same
   recipe and saved to ``quishguard/models/`` with ``model_card.json``.

Scores go to ``data/results/scores_*.parquet`` for ``scripts/evaluate.py``.
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from common import (
    DATASET,
    HOLDOUT_SOURCE,
    LOSO_SOURCE,
    MODELS,
    RESULTS,
    TW_LOGIN,
    elapsed,
    load_dataset,
    load_tw_test,
    load_url_set,
    make_logger,
    with_features,
    write_json,
)

from quishguard.features.lexical import MAIN_FEATURES, feature_spec_tag
from quishguard.model.shipped import CARD_FILE, MODEL_FILE, sha256_file
from quishguard.model.stage1 import (
    DOMAIN_CAP,
    LGBM_PARAMS,
    N_FOLDS,
    SEED,
    domain_folds,
    fit_isotonic,
    fit_l0,
    recall_at,
    threshold_at_fpr,
)

log = make_logger("train")
FPRS = {"suspicious": 0.01, "malicious": 0.001}


def print_balance(df: pd.DataFrame) -> None:
    """Class balance per source and share of path-bearing URLs per class, before training."""
    t = (
        df.groupby(["source", "label"])
        .agg(
            rows=("url", "size"),
            share_with_path=("has_path", "mean"),
            domains=("registered_domain", "nunique"),
        )
        .reset_index()
    )
    t["share_with_path"] = t["share_with_path"].round(3)
    log.info(f"class balance per source (label 1 = phishing):\n{t.to_string(index=False)}")
    c = df.groupby("label").agg(rows=("url", "size"), share_with_path=("has_path", "mean"))
    log.info(f"per class: {c.round(3).to_dict(orient='index')}")


def leak_checks(pool: pd.DataFrame, hold: pd.DataFrame) -> None:
    """Fail if a registered domain sits in two CV folds; report holdout / Taiwan overlap."""
    per_dom = pool.groupby("registered_domain")["fold"].nunique()
    if int(per_dom.max()) > 1:
        raise SystemExit(f"LEAK: {int((per_dom > 1).sum())} domains are in more than one fold")
    log.info(f"leak check: {len(per_dom):,} domains, each in exactly one fold")
    pool_doms = set(pool["registered_domain"])
    log.info(
        f"Mendeley holdout domains also in the pool: "
        f"{len(set(hold['registered_domain']) & pool_doms):,} of "
        f"{hold['registered_domain'].nunique():,}"
    )
    tw = load_tw_test()
    if len(tw):
        for part, g in tw.groupby("part"):
            n = len(set(g["registered_domain"]) & pool_doms)
            log.info(
                f"Taiwan {part} domains also in the pool: {n:,} of "
                f"{g['registered_domain'].nunique():,}"
            )


def splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    is_m = (df["source"] == HOLDOUT_SOURCE).to_numpy()
    pool = df[~is_m].reset_index(drop=True)
    hold = df[is_m & df["has_path"].to_numpy()].reset_index(drop=True)
    return pool, hold


def oof_scores(pool: pd.DataFrame, params: dict[str, Any]) -> tuple[np.ndarray, list[int]]:
    s = np.full(len(pool), np.nan)
    trees = []
    for k in range(N_FOLDS):
        tr = pool["fold"].to_numpy() != k
        m = fit_l0(pool[tr], params)
        s[~tr] = m.predict(pool[~tr])
        trees.append(m.best_iteration)
        log.info(f"  fold {k}: {m.best_iteration} trees")
    return s, trees


def stratum_thresholds(scores: np.ndarray, labels: np.ndarray, hp: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, s in (("path", True), ("bare", False)):
        legit = scores[(labels == 0) & (hp == s)]
        out[name] = {k: threshold_at_fpr(legit, f) for k, f in FPRS.items()}
        out[name]["n_legit"] = len(legit)
    return out


def cv_objective(pool: pd.DataFrame, s: np.ndarray) -> float:
    y, hp = pool["label"].to_numpy(), pool["has_path"].to_numpy()
    rec = []
    for st in (True, False):
        m = hp == st
        t = threshold_at_fpr(s[m & (y == 0)], 0.01)
        rec.append(recall_at(s[m], y[m], t))
    return float(np.nanmean(rec))


def tune(pool: pd.DataFrame, n: int) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    best: tuple[float, dict[str, Any]] = (-1.0, {})
    for i in range(n):
        p = {
            "num_leaves": int(rng.choice([15, 31, 63, 127])),
            "learning_rate": float(rng.choice([0.03, 0.05, 0.1])),
            "min_child_samples": int(rng.choice([20, 50, 100, 200])),
            "feature_fraction": float(rng.choice([0.7, 0.8, 0.9, 1.0])),
            "bagging_fraction": float(rng.choice([0.7, 0.8, 0.9])),
            "lambda_l1": float(rng.choice([0.0, 0.1, 1.0])),
            "lambda_l2": float(rng.choice([0.0, 1.0, 5.0])),
        }
        s, _ = oof_scores(pool, p)
        obj = cv_objective(pool, s)
        log.info(f"tune {i + 1}/{n}: recall@1%FPR {obj:.4f} {p}")
        if obj > best[0]:
            best = (obj, p)
    log.info(f"best config: {best}")
    return best[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tune", type=int, default=0, help="number of random configs (0 = defaults)")
    a = ap.parse_args(argv)
    t0 = time.time()
    df = with_features(load_dataset())
    print_balance(df)
    pool, hold = splits(df)
    pool["fold"] = domain_folds(pool["registered_domain"])
    leak_checks(pool, hold)
    log.info(
        f"pool {len(pool):,} rows ({int(pool['label'].sum()):,} phishing), "
        f"holdout {len(hold):,} rows"
    )
    for k in range(N_FOLDS):
        f = pool[pool["fold"] == k]
        n_lp = int(((f["label"] == 0) & f["has_path"]).sum())
        log.info(f"fold {k}: {len(f):,} rows, {n_lp:,} legitimate path-bearing")
        if n_lp < 1000:
            log.info("  WARNING: fewer than 1,000 legitimate path-bearing rows in this fold")

    params = tune(pool, a.tune) if a.tune else {}
    log.info("cross-validation (out-of-fold scores) ...")
    oof, trees = oof_scores(pool, params)
    y, hp = pool["label"].to_numpy(), pool["has_path"].to_numpy()
    th = stratum_thresholds(oof, y, hp)
    cal = fit_isotonic(oof, y)

    log.info("pool model -> holdout and Taiwan sets ...")
    m_pool = fit_l0(pool, params)
    tests = {
        "holdout": hold,
        "tw_test": load_tw_test(),
        "tw_login": load_url_set(TW_LOGIN, 0),
    }
    test_rows = []
    for name, t in tests.items():
        if len(t):
            test_rows.append(
                t.assign(frame=name, s=m_pool.predict(t))[
                    ["frame", "url", "registered_domain", "label", "has_path", "s"]
                    + [
                        c
                        for c in ("source", "part", "site_type", "institution_type")
                        if c in t.columns
                    ]
                ]
            )
        else:
            log.info(f"  {name}: no rows (file missing?)")

    log.info(f"leave-{LOSO_SOURCE}-out ...")
    is_cc = (pool["source"] == LOSO_SOURCE).to_numpy()
    loso = pd.DataFrame()
    if is_cc.any():
        m_cc = fit_l0(pool[~is_cc], params)
        loso = pool[is_cc][["url", "registered_domain", "label", "has_path"]].assign(
            s=m_cc.predict(pool[is_cc])
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    pool[
        ["url", "registered_domain", "source", "label", "has_path", "hosting_platform", "fold"]
    ].assign(s=oof).to_parquet(RESULTS / "scores_oof.parquet", index=False)
    if test_rows:
        pd.concat(test_rows, ignore_index=True).to_parquet(RESULTS / "scores_test.parquet")
    if len(loso):
        loso.to_parquet(RESULTS / f"scores_loso_{LOSO_SOURCE}.parquet", index=False)
    write_json(RESULTS / "thresholds.json", th)

    log.info("shipped model: retrain on all rows ...")
    m_all = fit_l0(df, params)
    MODELS.mkdir(parents=True, exist_ok=True)
    mf = MODELS / MODEL_FILE
    m_all.booster.save_model(str(mf), num_iteration=m_all.best_iteration)
    card = {
        "name": "QuishGuard L0 lexical LightGBM",
        "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "feature_spec": feature_spec_tag(),
        "features": list(MAIN_FEATURES),
        "model_file": MODEL_FILE,
        "model_sha256": sha256_file(mf),
        "model_bytes": mf.stat().st_size,
        "trees": m_all.best_iteration,
        "params": {**LGBM_PARAMS, **params, "seed": SEED},
        "recipe": {
            "domain_cap_per_domain_label": DOMAIN_CAP,
            "folds": N_FOLDS,
            "class_weights": "equal per class inside each has_path stratum",
            "early_stopping": "inner domain-grouped split",
        },
        "thresholds": th,
        "threshold_rule": "flag if raw score > threshold; suspicious = 1% FPR, "
        "malicious = 0.1% FPR, per stratum, on out-of-fold legitimate pool scores",
        "calibration": {"method": "isotonic on out-of-fold scores", **cal},
        "training_data": {
            "file": DATASET.name,
            "rows": len(df),
            "phishing": int(df["label"].sum()),
            "sources": df["source"].value_counts().to_dict(),
            "cv_trees": trees,
        },
        "licence_note": "training sources have different terms (OpenPhish: non-commercial); "
        "see data/SOURCES.md before commercial use",
    }
    write_json(MODELS / CARD_FILE, card)
    log.info(f"saved {mf} ({mf.stat().st_size / 1e6:.2f} MB, {m_all.best_iteration} trees)")
    log.info(f"CV recall@1%FPR (mean of strata): {cv_objective(pool, oof):.4f}")
    log.info(f"finished in {elapsed(t0)}. Next: python scripts/evaluate.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
