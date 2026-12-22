"""Strict evaluation of the L0 model, plus the conventional (random-split) comparison.

    python scripts/evaluate.py [--boot 1000] [--skip-conventional]

Reads the scores written by ``train_l0.py`` and reports, with 95% bootstrap CIs
resampled over registered domains:

- **Cross-validation (strict)**: domain-grouped 5-fold OOF on the pool; ROC-AUC,
  recall at 0.1/1/2/5% FPR with thresholds set per ``has_path`` stratum on OOF
  legitimate scores; accuracy / precision / recall / F1 at 0.5 and at the 1% threshold.
- **Mendeley holdout** (source-disjoint): AUC and recall at the shipped thresholds.
- **Leave-Common-Crawl-out**: false-positive rate on legitimate Common Crawl pages
  when Common Crawl is removed from training.
- **Taiwan scam set**: recall (phishing only). **Taiwan login set**: false alarms as
  counts with exact Clopper-Pearson intervals (legitimate only, small N).
- **Phishing on hosting platforms**: recall.
- **Conventional protocol** (for comparison with published work, NOT a strict
  number): random 80/20 row split, plain LightGBM, main + format + TLD features.

Writes ``data/results/metrics.json`` and ``docs/results.md``.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
from common import DOCS, LOSO_SOURCE, RESULTS, load_dataset, make_logger, with_features, write_json

from quishguard.features.lexical import MAIN_FEATURES, tld_feature
from quishguard.features.normalize import format_traits
from quishguard.model.stage1 import SEED, recall_at, threshold_at_fpr

log = make_logger("eval")
FPR_LEVELS = (0.001, 0.01, 0.02, 0.05)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def stratum_thr(oof: pd.DataFrame, fpr: float) -> dict[bool, float]:
    return {
        s: threshold_at_fpr(
            oof.loc[(oof["label"] == 0) & (oof["has_path"] == s), "s"].to_numpy(), fpr
        )
        for s in (True, False)
    }


def flags(df: pd.DataFrame, thr: dict[bool, float]) -> np.ndarray:
    t = np.where(df["has_path"].to_numpy(), thr[True], thr[False])
    return np.asarray(df["s"].to_numpy() > t)


def boot_ci(df: pd.DataFrame, stat: Any, n: int, seed: int = SEED) -> list[float]:
    """95% CI of ``stat(df)`` resampling registered domains with replacement."""
    if n <= 0 or len(df) == 0:
        return [float("nan"), float("nan")]
    groups = df.groupby("registered_domain").indices
    keys = list(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        idx = np.concatenate([groups[keys[i]] for i in pick])
        vals.append(stat(df.iloc[idx]))
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) else [np.nan] * 2


def clopper_pearson(k: int, n: int) -> list[float]:
    from scipy.stats import beta

    if n == 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def classification(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = float((pred == y).mean())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def strict_cv(oof: pd.DataFrame, n_boot: int) -> dict[str, Any]:
    y = oof["label"].to_numpy()
    out: dict[str, Any] = {"rows": len(oof), "auc": auc(oof["s"].to_numpy(), y)}
    for fpr in FPR_LEVELS:
        thr = stratum_thr(oof, fpr)
        key = f"fpr_{fpr * 100:g}pct"
        cell: dict[str, Any] = {}
        for name, part in (
            ("overall", oof),
            ("path", oof[oof["has_path"]]),
            ("bare", oof[~oof["has_path"]]),
        ):

            def rec(d: pd.DataFrame, thr: dict[bool, float] = thr) -> float:
                f = flags(d, thr)
                pos = d["label"].to_numpy() == 1
                return float(f[pos].mean()) if pos.any() else float("nan")

            cell[name] = {"recall": rec(part)}
            if fpr == 0.01:
                cell[name]["recall_ci"] = boot_ci(part, rec, n_boot)
        cell["realised_fpr"] = float(flags(oof, thr)[y == 0].mean())
        out[key] = cell
    out["auc_ci"] = boot_ci(
        oof, lambda d: auc(d["s"].to_numpy(), d["label"].to_numpy()), min(n_boot, 200)
    )
    out["at_0.5"] = classification(y, (oof["s"].to_numpy() > 0.5).astype(int))
    out["at_1pct_threshold"] = classification(y, flags(oof, stratum_thr(oof, 0.01)).astype(int))
    hp_phish = oof[(oof["label"] == 1) & oof["hosting_platform"]]
    out["hosting_platform_phishing_recall_1pct"] = (
        float(flags(hp_phish, stratum_thr(oof, 0.01)).mean()) if len(hp_phish) else None
    )
    return out


def test_sets(oof: pd.DataFrame, test: pd.DataFrame, n_boot: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    thr1, thr01 = stratum_thr(oof, 0.01), stratum_thr(oof, 0.001)
    h = test[test["frame"] == "holdout"]
    if len(h):
        y = h["label"].to_numpy()
        hd: dict[str, Any] = {
            "rows": len(h),
            "phishing": int(y.sum()),
            "auc": auc(h["s"].to_numpy(), y),
        }
        for fpr in FPR_LEVELS:
            hd[f"recall_at_pool_fpr_{fpr * 100:g}pct"] = recall_at(
                h["s"].to_numpy(), y, stratum_thr(oof, fpr)[True]
            )
        # thresholds set on the holdout's own legitimate rows (as in the paper's holdout table)
        hl = h.loc[h["label"] == 0, "s"].to_numpy()
        hd["recall_at_own_1pct_fpr"] = recall_at(h["s"].to_numpy(), y, threshold_at_fpr(hl, 0.01))
        hd["recall_at_own_1pct_fpr_ci"] = boot_ci(
            h,
            lambda d: recall_at(
                d["s"].to_numpy(),
                d["label"].to_numpy(),
                threshold_at_fpr(d.loc[d["label"] == 0, "s"].to_numpy(), 0.01),
            ),
            n_boot,
        )
        hd["fpr_at_pool_1pct"] = float(flags(h, thr1)[y == 0].mean()) if (y == 0).any() else None
        out["mendeley_holdout"] = hd
    tw = test[test["frame"] == "tw_test"]
    if len(tw):
        out["taiwan_test"] = taiwan(tw, oof, n_boot)
    lg = test[test["frame"] == "tw_login"]
    if len(lg):
        d = {"rows": len(lg), "note": "legitimate only; false alarms as counts"}
        for lvl, thr in (("1pct", thr1), ("0.1pct", thr01)):
            k = int(flags(lg, thr).sum())
            d[f"false_alarms_{lvl}"] = f"{k} of {len(lg)}"
            d[f"false_alarm_rate_{lvl}_ci95"] = clopper_pearson(k, len(lg))
        out["taiwan_login"] = d
    return out


def taiwan(tw: pd.DataFrame, oof: pd.DataFrame, n_boot: int) -> dict[str, Any]:
    """Taiwan test set: NPA 165 scam domains (bare) + held-out .tw Common Crawl pages.

    Thresholds are the pool's per-stratum OOF thresholds (shipped rule); nothing is
    tuned on this set. The two parts differ in path presence (scam rows are bare,
    legitimate rows have paths), so AUC here partly measures that difference.
    """
    y = tw["label"].to_numpy()
    scam, legit = tw[tw["label"] == 1], tw[tw["label"] == 0]
    d: dict[str, Any] = {
        "rows": len(tw),
        "scam_rows": len(scam),
        "legit_tw_rows": len(legit),
        "share_with_path": {
            "scam": float(scam["has_path"].mean()) if len(scam) else None,
            "legit_tw": float(legit["has_path"].mean()) if len(legit) else None,
        },
        "auc": auc(tw["s"].to_numpy(), y),
        "auc_ci": boot_ci(
            tw, lambda x: auc(x["s"].to_numpy(), x["label"].to_numpy()), min(n_boot, 200)
        ),
        "note": "scam rows are bare domains and legitimate rows have paths: AUC partly "
        "reflects path presence; read recall and FPR at the shipped thresholds first",
    }
    for lvl, fpr in (("1pct", 0.01), ("0.1pct", 0.001)):
        thr = stratum_thr(oof, fpr)
        d[f"recall_scam_{lvl}"] = float(flags(scam, thr).mean()) if len(scam) else None
        d[f"fpr_legit_tw_{lvl}"] = float(flags(legit, thr).mean()) if len(legit) else None
    thr1 = stratum_thr(oof, 0.01)
    if len(scam):
        d["recall_scam_1pct_ci"] = boot_ci(scam, lambda x: float(flags(x, thr1).mean()), n_boot)
        if "site_type" in scam.columns:
            d["recall_scam_1pct_by_site_type"] = {
                str(k): {"n": len(g), "recall": float(flags(g, thr1).mean())}
                for k, g in scam.groupby(scam["site_type"].fillna(""))
            }
        # scam alone, by stratum: every scam row is bare, so this is the bare threshold
        d["recall_scam_1pct_bare_only"] = (
            float(flags(scam[~scam["has_path"]], thr1).mean())
            if (~scam["has_path"]).any()
            else None
        )
    if len(legit):
        k = int(flags(legit, thr1).sum())
        d["fpr_legit_tw_1pct_ci95"] = clopper_pearson(k, len(legit))
    return d


def loso(oof: pd.DataFrame, cc: pd.DataFrame) -> dict[str, Any]:
    if not len(cc):
        return {}
    thr1 = stratum_thr(oof, 0.01)
    return {
        "rows": len(cc),
        "fpr_1pct": float(flags(cc, thr1).mean()),
        "fpr_1pct_path": float(flags(cc[cc["has_path"]], thr1).mean())
        if cc["has_path"].any()
        else None,
        "note": f"{LOSO_SOURCE} legitimate rows scored by a model trained without {LOSO_SOURCE}",
    }


def conventional(seed: int = SEED) -> dict[str, Any]:
    """Random 80/20 row split, plain LightGBM, main + format + TLD features (not strict)."""
    import lightgbm as lgb

    df = with_features(load_dataset())
    fmt = pd.DataFrame([format_traits(u) for u in df["raw_url"].astype(str)])
    tld = df["url"].map(tld_feature).astype("category").cat.codes
    x = pd.concat([df[list(MAIN_FEATURES)].astype(float), fmt], axis=1).assign(tld=tld)
    y = df["label"].to_numpy()
    rng = np.random.default_rng(seed)
    te = rng.random(len(df)) < 0.2
    out: dict[str, Any] = {
        "protocol": "random 80/20 split, main+format+TLD features",
        "strict": False,
    }
    for name, cols in (("main_only", list(MAIN_FEATURES)), ("main_format_tld", list(x.columns))):
        b = lgb.train(
            {"objective": "binary", "verbose": -1, "seed": seed, "num_leaves": 63},
            lgb.Dataset(
                x.loc[~te, cols], y[~te], categorical_feature=["tld"] if "tld" in cols else "auto"
            ),
            num_boost_round=300,
        )
        s = np.asarray(b.predict(x.loc[te, cols]), dtype=np.float64)
        t1 = threshold_at_fpr(s[y[te] == 0], 0.01)
        out[name] = {
            "auc": auc(s, y[te]),
            **classification(y[te], (s > 0.5).astype(int)),
            "recall_at_1pct_fpr": recall_at(s, y[te], t1),
        }
    return out


def pct(v: Any) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.1f}%"


def write_report(m: dict[str, Any]) -> None:
    cv = m["strict_cv"]
    L = [
        "# QuishGuard L0: evaluation results",
        "",
        "Generated by `scripts/evaluate.py` from `data/results/`. Strict numbers use "
        "domain-grouped splits; no website is on both sides of any split.",
        "",
        "## Strict cross-validation (pool, out-of-fold)",
        "",
        f"- Rows: {cv['rows']:,}; ROC-AUC {cv['auc']:.3f} (95% CI {cv['auc_ci'][0]:.3f}-"
        f"{cv['auc_ci'][1]:.3f})",
        "",
        "| FPR level | recall overall | path | bare | realised FPR |",
        "|---|---|---|---|---|",
    ]
    for fpr in FPR_LEVELS:
        c = cv[f"fpr_{fpr * 100:g}pct"]
        L.append(
            f"| {fpr * 100:g}% | {pct(c['overall']['recall'])} | {pct(c['path']['recall'])} "
            f"| {pct(c['bare']['recall'])} | {pct(c['realised_fpr'])} |"
        )
    L += [
        "",
        f"At 0.5: accuracy {pct(cv['at_0.5']['accuracy'])}, F1 {cv['at_0.5']['f1']:.3f}. "
        f"At the 1% threshold: accuracy {pct(cv['at_1pct_threshold']['accuracy'])}.",
        "",
    ]
    t = m.get("tests", {})
    if "mendeley_holdout" in t:
        h = t["mendeley_holdout"]
        L += [
            "## Mendeley holdout (source-disjoint)",
            "",
            f"- {h['rows']:,} rows; ROC-AUC {h['auc']:.3f}; recall at 1% FPR (holdout's own "
            f"threshold) {pct(h['recall_at_own_1pct_fpr'])}; recall at the pool 1% threshold "
            f"{pct(h['recall_at_pool_fpr_1pct'])}.",
            "",
        ]
    if "taiwan_test" in t:
        g = t["taiwan_test"]
        L += [
            "## Taiwan test set (separate from the main metrics)",
            "",
            f"- {g['scam_rows']:,} NPA 165 scam domains (all bare) + {g['legit_tw_rows']:,} "
            "held-out `.tw` Common Crawl pages (never in training).",
            f"- Recall on the scam domains at the 1% / 0.1% thresholds: "
            f"{pct(g['recall_scam_1pct'])} / {pct(g['recall_scam_0.1pct'])}.",
            f"- FPR on the held-out `.tw` pages at 1% / 0.1%: {pct(g['fpr_legit_tw_1pct'])} / "
            f"{pct(g['fpr_legit_tw_0.1pct'])}.",
            f"- ROC-AUC {g['auc']:.3f} (partly reflects bare vs path-bearing; see note).",
            "",
        ]
    if "taiwan_login" in t:
        g = t["taiwan_login"]
        L += [
            "## Taiwan login pages (legitimate only)",
            "",
            f"- False alarms at 1%: {g['false_alarms_1pct']}; at 0.1%: {g['false_alarms_0.1pct']} "
            "(before the allowlist).",
            "",
        ]
    if m.get("loso_commoncrawl"):
        L += [
            "## Leave-Common-Crawl-out",
            "",
            f"- FPR at the 1% threshold on unseen Common Crawl pages: "
            f"{pct(m['loso_commoncrawl']['fpr_1pct'])}.",
            "",
        ]
    if m.get("conventional"):
        c = m["conventional"]
        L += [
            "## Conventional protocol (NOT strict; for comparison with published work)",
            "",
            "| features | accuracy at 0.5 | recall at 1% FPR | AUC |",
            "|---|---|---|---|",
        ]
        for k in ("main_only", "main_format_tld"):
            L.append(
                f"| {k} | {pct(c[k]['accuracy'])} | {pct(c[k]['recall_at_1pct_fpr'])} "
                f"| {c[k]['auc']:.3f} |"
            )
        L.append("")
    DOCS.mkdir(exist_ok=True)
    (DOCS / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--skip-conventional", action="store_true")
    a = ap.parse_args(argv)
    oof = pd.read_parquet(RESULTS / "scores_oof.parquet")
    tp = RESULTS / "scores_test.parquet"
    test = pd.read_parquet(tp) if tp.exists() else pd.DataFrame(columns=["frame"])
    cp = RESULTS / f"scores_loso_{LOSO_SOURCE}.parquet"
    cc = pd.read_parquet(cp) if cp.exists() else pd.DataFrame()
    m: dict[str, Any] = {
        "strict_cv": strict_cv(oof, a.boot),
        "tests": test_sets(oof, test, a.boot),
        "loso_commoncrawl": loso(oof, cc),
    }
    if not a.skip_conventional:
        log.info("conventional random-split comparison ...")
        m["conventional"] = conventional()
    write_json(RESULTS / "metrics.json", m)
    write_report(m)
    log.info(
        json.dumps(
            {
                "cv_auc": m["strict_cv"]["auc"],
                "cv_recall_1pct": m["strict_cv"]["fpr_1pct"]["overall"]["recall"],
            }
        )
    )
    log.info(f"wrote {RESULTS / 'metrics.json'} and {DOCS / 'results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
