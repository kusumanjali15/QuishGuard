"""Tier-2 experiment: does a multilingual MiniLM encoder on top of L0 help? (pre-registered rule)

    pip install -e ".[train,tier2]"
    python scripts/tier2_experiment.py embed     # once; resumable, CPU, can take ~30-60 min
    python scripts/tier2_experiment.py run       # train / score / decide

Run ``scripts/train_l0.py`` first: A = L0 is read from ``data/results/scores_*.parquet``.

- **B** = Tier 2 alone: LightGBM on the 412-column fused input (28 lexical features +
  384-dim ``paraphrase-multilingual-MiniLM-L12-v2`` embedding of ``normalize_url(url)``,
  64 tokens), same recipe, folds and seed as L0.
- **C** = cascade: Tier 1 clears ``s1 <= tau`` (tau = the 25th, 50th or 75th percentile of
  legitimate OOF L0 scores per stratum, i.e. escalate the top 75/50/25% of legitimate
  traffic); escalated URLs are judged by Tier 2. The candidate is chosen on CV only.

Decision rule (fixed in advance), B and C each vs A:
1. Mendeley-holdout recall at 1% FPR improves by >= 3 points;
2. false alarms on the Taiwan login pages at 1% not higher than A's;
3. leave-Common-Crawl-out FPR at 1% not higher than A's;
4. median single-URL latency < 20 ms on this machine.

Writes ``data/results/tier2/*`` and ``docs/tier2_experiment.md``. The cascade code
itself is ``quishguard/cascade/`` (not used by ``scan``).
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import pandas as pd
from common import (
    DOCS,
    LOSO_SOURCE,
    OPEN,
    RESULTS,
    TW_LOGIN,
    load_dataset,
    load_url_set,
    make_logger,
    with_features,
    write_json,
)

from quishguard.cascade.fusion import fuse
from quishguard.features.lexical import MAIN_FEATURES, main_features
from quishguard.features.normalize import normalize_url
from quishguard.model.stage1 import (
    DOMAIN_CAP,
    SEED,
    LGBMStage1,
    cap_per_group,
    domain_folds,
    recall_at,
    stratum_class_weights,
    threshold_at_fpr,
)

log = make_logger("tier2")
T2 = RESULTS / "tier2"
EMB_DIR = OPEN / "tier2"
CHUNK = 8192
QUANTILES = (0.25, 0.50, 0.75)


# ------------------------------------------------------------------ data


def frames() -> dict[str, pd.DataFrame]:
    df = with_features(load_dataset())
    is_m = (df["source"] == "mendeley").to_numpy()
    pool = df[~is_m].reset_index(drop=True)
    pool["fold"] = domain_folds(pool["registered_domain"])
    hold = df[is_m & df["has_path"].to_numpy()].reset_index(drop=True)
    return {"pool": pool, "holdout": hold, "tw_login": load_url_set(TW_LOGIN, 0)}


def all_texts(fr: dict[str, pd.DataFrame]) -> list[str]:
    urls = pd.concat([f["url"] for f in fr.values() if len(f)], ignore_index=True)
    return sorted({normalize_url(u) or u for u in urls})


def embed(fr: dict[str, pd.DataFrame]) -> None:
    from quishguard.cascade.encoder import MiniLMEncoder

    EMB_DIR.mkdir(parents=True, exist_ok=True)
    texts = all_texts(fr)
    pd.DataFrame({"text": texts}).to_parquet(EMB_DIR / "texts.parquet", index=False)
    enc = MiniLMEncoder(max_seq_length=64)
    write_json(EMB_DIR / "encoder_config.json", enc.config())
    n_chunks = (len(texts) + CHUNK - 1) // CHUNK
    t0 = time.time()
    for c in range(n_chunks):
        p = EMB_DIR / f"emb_{c:04d}.npy"
        if p.exists():
            continue
        e = enc.encode_texts(texts[c * CHUNK : (c + 1) * CHUNK], allow_empty=True)
        np.save(p, e)
        rate = (c + 1) / (time.time() - t0)
        log.info(f"chunk {c + 1}/{n_chunks}; ETA {(n_chunks - c - 1) / rate / 60:.0f} min")
    log.info(f"embedded {len(texts):,} texts")


class Lookup:
    def __init__(self) -> None:
        texts = pd.read_parquet(EMB_DIR / "texts.parquet")["text"].tolist()
        n_chunks = (len(texts) + CHUNK - 1) // CHUNK
        self.emb = np.concatenate([np.load(EMB_DIR / f"emb_{c:04d}.npy") for c in range(n_chunks)])
        self.idx = {t: i for i, t in enumerate(texts)}

    def __call__(self, urls: pd.Series) -> np.ndarray:
        return self.emb[[self.idx[normalize_url(u) or u] for u in urls]]


class FusedLGBM(LGBMStage1):
    lookup: Lookup | None = None

    def _matrix(self, rows: pd.DataFrame) -> pd.DataFrame:
        assert self.lookup is not None
        return fuse(rows[list(MAIN_FEATURES)], self.lookup(rows["url"]))


def fit_t2(train: pd.DataFrame, lookup: Lookup) -> FusedLGBM:
    keep = cap_per_group(train["registered_domain"] + "|" + train["label"].astype(str), DOMAIN_CAP)
    tr = train[keep].reset_index(drop=True)
    m = FusedLGBM(seed=SEED)
    m.lookup = lookup
    m.fit(tr, tr["label"].to_numpy(), stratum_class_weights(tr["label"], tr["has_path"]))
    return m


# ------------------------------------------------------------------ evaluation


def thr_by_stratum(s: np.ndarray, y: np.ndarray, hp: np.ndarray, fpr: float) -> dict[bool, float]:
    return {st: threshold_at_fpr(s[(y == 0) & (hp == st)], fpr) for st in (True, False)}


def flag(s: np.ndarray, hp: np.ndarray, thr: dict[bool, float]) -> np.ndarray:
    return np.asarray(s > np.where(hp, thr[True], thr[False]))


def summarise(
    name: str,
    oof: np.ndarray,
    pool: pd.DataFrame,
    hold: np.ndarray,
    hold_df: pd.DataFrame,
    login: np.ndarray,
    login_df: pd.DataFrame,
    cc: np.ndarray,
    cc_df: pd.DataFrame,
) -> dict[str, Any]:
    y, hp = pool["label"].to_numpy(), pool["has_path"].to_numpy()
    th = thr_by_stratum(oof, y, hp, 0.01)
    hy = hold_df["label"].to_numpy()
    out: dict[str, Any] = {"model": name}
    out["cv_recall_1pct"] = float(flag(oof, hp, th)[y == 1].mean())
    out["holdout_recall_1pct"] = recall_at(hold, hy, threshold_at_fpr(hold[hy == 0], 0.01))
    out["tw_login_false_alarms_1pct"] = (
        int(flag(login, login_df["has_path"].to_numpy(), th).sum()) if len(login_df) else None
    )
    out["cc_out_fpr_1pct"] = (
        float(flag(cc, cc_df["has_path"].to_numpy(), th).mean()) if len(cc_df) else None
    )
    return out


def latency(fn: Any, urls: list[str]) -> float:
    for u in urls[:10]:
        fn(u)
    ts = []
    for u in urls:
        t = time.perf_counter()
        fn(u)
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def run(fr: dict[str, pd.DataFrame]) -> None:
    from quishguard.cascade.encoder import MiniLMEncoder

    T2.mkdir(parents=True, exist_ok=True)
    pool, hold, login = fr["pool"], fr["holdout"], fr["tw_login"]
    lookup = Lookup()
    a_oof = pd.read_parquet(RESULTS / "scores_oof.parquet")
    assert (a_oof["url"].to_numpy() == pool["url"].to_numpy()).all(), "re-run train_l0.py"
    a_test = pd.read_parquet(RESULTS / "scores_test.parquet")
    a_cc_p = RESULTS / f"scores_loso_{LOSO_SOURCE}.parquet"
    a_cc = pd.read_parquet(a_cc_p) if a_cc_p.exists() else pd.DataFrame(columns=["s", "has_path"])
    s1 = a_oof["s"].to_numpy()

    log.info("Tier 2 out-of-fold ...")
    s2 = np.full(len(pool), np.nan)
    for k in range(5):
        tr = pool["fold"].to_numpy() != k
        s2[~tr] = fit_t2(pool[tr], lookup).predict(pool[~tr])
        log.info(f"  fold {k} done")
    m_full = fit_t2(pool, lookup)
    h2, l2 = m_full.predict(hold), m_full.predict(login) if len(login) else np.zeros(0)
    is_cc = (pool["source"] == LOSO_SOURCE).to_numpy()
    cc_df = pool[is_cc]
    c2 = fit_t2(pool[~is_cc], lookup).predict(cc_df) if is_cc.any() else np.zeros(0)

    h1 = a_test.loc[a_test["frame"] == "holdout", "s"].to_numpy()
    l1 = a_test.loc[a_test["frame"] == "tw_login", "s"].to_numpy()
    c1 = a_cc["s"].to_numpy()
    rows = [
        summarise("A (L0)", s1, pool, h1, hold, l1, login, c1, cc_df),
        summarise("B (Tier 2 alone)", s2, pool, h2, hold, l2, login, c2, cc_df),
    ]

    # cascade candidates: combined score = s2 if escalated else 0
    y, hp = pool["label"].to_numpy(), pool["has_path"].to_numpy()
    best: dict[str, Any] | None = None
    for q in QUANTILES:
        tau = {st: float(np.quantile(s1[(y == 0) & (hp == st)], q)) for st in (True, False)}

        def comb(
            a: np.ndarray, b: np.ndarray, h: np.ndarray, tau: dict[bool, float] = tau
        ) -> np.ndarray:
            return np.where(flag(a, h, tau), b, 0.0)

        r = summarise(
            f"C (cascade, tau=q{int(q * 100)})",
            comb(s1, s2, hp),
            pool,
            comb(h1, h2, hold["has_path"].to_numpy()),
            hold,
            comb(l1, l2, login["has_path"].to_numpy()) if len(login) else l1,
            login,
            comb(c1, c2, cc_df["has_path"].to_numpy()) if len(cc_df) else c1,
            cc_df,
        )
        r["escalation_rate_legit_cv"] = float(1 - q)
        r["tau"] = {str(k): v for k, v in tau.items()}
        rows.append(r)
        if best is None or r["cv_recall_1pct"] > best["cv_recall_1pct"]:
            best = r
    assert best is not None

    log.info("latency (single URL, CPU) ...")
    urls = hold["url"].sample(min(300, len(hold)), random_state=SEED).tolist()
    enc = MiniLMEncoder(max_seq_length=64)
    booster, n_iter = m_full.booster, m_full.best_iteration

    def t2(u: str) -> float:
        x = pd.DataFrame([main_features(u)], columns=list(MAIN_FEATURES))
        e = enc.encode_texts([normalize_url(u)])
        return float(booster.predict(fuse(x, e), num_iteration=n_iter)[0])

    lat_b = latency(t2, urls)
    a_lat = None
    bench = RESULTS / "benchmark.json"
    if bench.exists():
        a_lat = json.loads(bench.read_text())["median_ms"]
    a_row, b_row = rows[0], rows[1]
    a_row["median_latency_ms"] = a_lat
    b_row["median_latency_ms"] = lat_b
    best["median_latency_ms_upper_bound"] = (a_lat or 0) + lat_b

    def decide(r: dict[str, Any], lat: float) -> dict[str, Any]:
        c = {
            "holdout_gain_ge_3pts": r["holdout_recall_1pct"] - a_row["holdout_recall_1pct"] >= 0.03,
            "tw_login_not_worse": (r["tw_login_false_alarms_1pct"] or 0)
            <= (a_row["tw_login_false_alarms_1pct"] or 0),
            "cc_out_not_worse": (r["cc_out_fpr_1pct"] or 0) <= (a_row["cc_out_fpr_1pct"] or 0),
            "latency_lt_20ms": lat < 20.0,
        }
        return {**c, "adopt": all(c.values())}

    decision = {
        "B": decide(b_row, lat_b),
        "C": decide(best, best["median_latency_ms_upper_bound"]),
        "C_candidate": best["model"],
    }
    write_json(T2 / "results.json", {"rows": rows, "decision": decision})
    L = [
        "# Tier-2 experiment (MiniLM encoder)",
        "",
        "Generated by `scripts/tier2_experiment.py`. Recall and FPR at the 1% thresholds.",
        "",
        "| model | CV recall | holdout recall | TW login false alarms | CC-out FPR |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        L.append(
            f"| {r['model']} | {r['cv_recall_1pct']:.3f} | {r['holdout_recall_1pct']:.3f} | "
            f"{r['tw_login_false_alarms_1pct']} | {r['cc_out_fpr_1pct']} |"
        )
    L += [
        "",
        f"Latency (median, single URL): A {a_lat} ms, B {lat_b:.1f} ms.",
        "",
        f"Decision: B adopt = {decision['B']['adopt']}; {best['model']} adopt = "
        f"{decision['C']['adopt']}.",
        "",
        "```",
        str(decision),
        "```",
    ]
    (DOCS / "tier2_experiment.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info(f"decision: {decision}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["embed", "run"])
    a = ap.parse_args(argv)
    fr = frames()
    embed(fr) if a.step == "embed" else run(fr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
