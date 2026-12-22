"""Build the training set and the Taiwan test set from the raw sources (no network).

    python scripts/build_dataset.py [--tranco-cap 100000 --tw-holdout 0.2 --seed 0]

Training set ``data/open/urls_labeled.csv``, per source ``data/raw/<source>.csv``:

1. normalise (``normalize_url``) and drop rows that normalise to nothing;
2. Common Crawl only: drop obvious error pages (``error``, ``404``, ``notfound`` or
   ``aspxerrorpath`` in the path or query, case-insensitive);
3. de-duplicate; drop URLs that occur with **both** labels (label conflicts);
4. add ``registered_domain``, ``has_path`` and ``hosting_platform``;
5. Tranco gives bare domains only: a seeded sample of ``--tranco-cap`` rows is kept;
6. **Taiwan legitimate holdout**: ``--tw-holdout`` (20%) of the ``.tw`` registered
   domains in Common Crawl, chosen with ``--seed``, are removed from training. Every
   training row on one of those domains (any source) is removed too, so the test
   domains are never seen in training.

Taiwan test set ``data/open/tw_test.csv`` (``part`` column):

- ``scam`` (label 1): ``data/manual/tw_scam.csv`` (NPA 165, bare domains), de-duplicated,
  minus every domain that also appears in PhishTank, PhiUSIIL, the **full** Tranco
  list or Common Crawl (compared by registered domain, hosting-platform aware). The
  removed domains are listed in ``data/open/tw_scam_overlaps.csv``;
- ``legit_tw`` (label 0): the held-out ``.tw`` Common Crawl pages.

Everything removed is counted in ``data/open/build_report.json``.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tldextract
from common import (
    DATASET,
    MANUAL,
    OPEN,
    RAW,
    TW_LOGIN,
    TW_SCAM,
    TW_TEST,
    make_logger,
    write_json,
)

from quishguard.features.lexical import is_ip_host, registered_domain
from quishguard.features.normalize import normalize_url, split_normalized

log = make_logger("build")
SOURCES = ("phishtank", "openphish", "phiusiil", "mendeley", "tranco", "commoncrawl")
OVERLAP_SOURCES = ("phishtank", "phiusiil", "tranco", "commoncrawl")
ERROR_PAGE = re.compile(r"error|404|notfound|aspxerrorpath", re.IGNORECASE)
_PSL = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)


def hosting_platform(host: str) -> bool:
    return bool(host) and not is_ip_host(host) and bool(_PSL(host).is_private)


def site_key(url: str) -> str:
    """Registered domain, hosting-platform aware: ``a.github.io`` stays ``a.github.io``."""
    host = split_normalized(normalize_url(url)).host
    if not host or is_ip_host(host):
        return host
    ext = _PSL(host)
    return f"{ext.domain}.{ext.suffix}" if ext.domain and ext.suffix else host


def is_error_page(url: str) -> bool:
    p = split_normalized(url)
    return bool(ERROR_PAGE.search(p.path + "?" + p.query))


OPTIONAL_INPUTS = {
    RAW / "mendeley.csv": "no Mendeley holdout: the source-disjoint holdout numbers will be "
    "missing",
    RAW / "commoncrawl.csv": "no Common Crawl pages: fewer legitimate path-bearing rows, "
    "no leave-Common-Crawl-out test and no Taiwan legitimate side",
    TW_SCAM: "no Taiwan scam set: no Taiwan recall number",
    TW_LOGIN: "no Taiwan login pages: no Taiwan login false-alarm count",
    MANUAL / "allowlist.csv": "no allowlist: Taiwanese bank/government links are scored by "
    "the model alone",
}


def report_missing_inputs() -> list[str]:
    """Log optional inputs that are absent (or an allowlist with no domains); never fails."""
    missing = []
    for path, consequence in OPTIONAL_INPUTS.items():
        empty = path.exists() and path.name == "allowlist.csv" and _no_rows(path)
        if not path.exists() or empty:
            state = "EMPTY" if empty else "MISSING"
            log.info(f"{state}: {path.relative_to(RAW.parent.parent)}: {consequence}")
            missing.append(str(path.relative_to(RAW.parent.parent)))
    return missing


def _no_rows(path: Path) -> bool:
    lines = [x for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    return len([x for x in lines[1:] if not x.startswith("#")]) == 0


# ------------------------------------------------------------------ training set


def load_source(src: str, a: argparse.Namespace, report: dict[str, Any]) -> pd.DataFrame | None:
    p = RAW / f"{src}.csv"
    if not p.exists():
        log.info(f"{src}: missing ({p.name}), skipped")
        return None
    df = pd.read_csv(p, dtype={"url": str}, usecols=lambda c: c in ("url", "label"))
    n0 = len(df)
    df = df.dropna(subset=["url"])
    df["raw_url"] = df["url"]
    df["url"] = df["url"].map(normalize_url)
    df = df[df["url"] != ""]
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(["url", "label"])
    rep: dict[str, Any] = {"raw_rows": n0}
    if src == "commoncrawl":
        err = df["url"].map(is_error_page)
        rep["error_pages_dropped"] = int(err.sum())
        log.info(f"commoncrawl: dropped {int(err.sum()):,} error pages")
        df = df[~err]
    if src == "tranco" and len(df) > a.tranco_cap:
        df = df.sample(a.tranco_cap, random_state=a.seed)
    df["source"] = src
    rep["kept"] = len(df)
    report[src] = rep
    log.info(f"{src}: {n0:,} raw -> {len(df):,}")
    return df


def tw_holdout_domains(df: pd.DataFrame, frac: float, seed: int) -> set[str]:
    cc = df[(df["source"] == "commoncrawl") & df["registered_domain"].str.endswith(".tw")]
    doms = np.array(sorted(cc["registered_domain"].unique()))
    if len(doms) == 0:
        return set()
    rng = np.random.default_rng(seed)
    k = max(1, round(frac * len(doms)))
    return set(rng.choice(doms, size=k, replace=False).tolist())


# ------------------------------------------------------------------ Taiwan scam set


def clean_tw_scam(report: dict[str, Any]) -> pd.DataFrame:
    """De-duplicated scam domains minus any overlap with the training sources."""
    t = pd.read_csv(TW_SCAM, dtype=str)
    n0 = len(t)
    t["url"] = t["url"].map(lambda u: normalize_url(str(u)))
    t = t[t["url"] != ""].drop_duplicates("url").reset_index(drop=True)
    t["key"] = t["url"].map(site_key)
    t["platform"] = t["url"].map(lambda u: hosting_platform(split_normalized(u).host))
    n_dedup = len(t)
    log.info(f"tw_scam: {n0:,} rows -> {n_dedup:,} after de-duplication")

    hit = pd.DataFrame(False, index=t.index, columns=list(OVERLAP_SOURCES))
    for src in OVERLAP_SOURCES:
        p = RAW / f"{src}.csv"
        if not p.exists():
            continue
        urls = pd.read_csv(p, usecols=["url"], dtype=str)["url"].dropna()  # full list
        keys = set(urls.map(site_key))
        hit[src] = t["key"].isin(keys)
        log.info(f"tw_scam: {int(hit[src].sum()):,} domains also in {src}")
    any_hit = hit.any(axis=1)
    ov = t[any_hit].assign(
        in_sources=hit[any_hit].apply(lambda r: ",".join(c for c in hit.columns if r[c]), axis=1)
    )
    ov[["url", "key", "platform", "in_sources"]].to_csv(
        OPEN / "tw_scam_overlaps.csv", index=False, encoding="utf-8"
    )
    for src in ("tranco", "commoncrawl"):
        sub = ov[hit.loc[any_hit, src]]
        if len(sub):
            log.info(
                f"tw_scam overlaps with {src} ({len(sub)}): "
                + ", ".join(
                    f"{k}{' [platform]' if p else ''}"
                    for k, p in zip(sub["key"], sub["platform"], strict=True)
                )
            )
    kept = t[~any_hit].reset_index(drop=True)
    report["tw_scam_cleaning"] = {
        "raw_rows": n0,
        "after_dedup": n_dedup,
        "overlap_by_source": {c: int(hit[c].sum()) for c in OVERLAP_SOURCES},
        "removed_total": int(any_hit.sum()),
        "removed_platform_domains": int(ov["platform"].sum()),
        "kept": len(kept),
        "note": "overlap counts are not exclusive (a domain can be in several sources); "
        "full list in data/open/tw_scam_overlaps.csv",
    }
    log.info(f"tw_scam: removed {int(any_hit.sum()):,} overlapping domains, kept {len(kept):,}")
    return kept


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tranco-cap", type=int, default=100_000)
    ap.add_argument("--tw-holdout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    OPEN.mkdir(parents=True, exist_ok=True)

    missing = report_missing_inputs()
    report: dict[str, Any] = {}
    parts = [p for s in SOURCES if (p := load_source(s, a, report)) is not None]
    if not parts:
        raise SystemExit("no raw sources found in data/raw/ (run scripts/fetch_open_data.py)")
    df = pd.concat(parts, ignore_index=True)

    both = df.groupby("url")["label"].nunique()
    conflicts = set(both[both > 1].index)
    df = df[~df["url"].isin(conflicts)]
    df = df.drop_duplicates("url").reset_index(drop=True)  # first source wins
    log.info(f"dropped {len(conflicts):,} URLs with conflicting labels")

    hosts = df["url"].map(lambda u: split_normalized(u).host)
    df["registered_domain"] = df["url"].map(registered_domain)
    df["has_path"] = df["url"].map(lambda u: bool(split_normalized(u).path))
    df["hosting_platform"] = hosts.map(hosting_platform)

    # Taiwan legitimate holdout: 20% of the .tw Common Crawl domains, out of training
    held = tw_holdout_domains(df, a.tw_holdout, a.seed)
    in_held = df["registered_domain"].isin(held)
    tw_legit = df[in_held & (df["source"] == "commoncrawl")]
    other_removed = df[in_held & (df["source"] != "commoncrawl")]
    df = df[~in_held].reset_index(drop=True)
    report["tw_legit_holdout"] = {
        "fraction": a.tw_holdout,
        "seed": a.seed,
        "domains": len(held),
        "cc_pages": len(tw_legit),
        "other_training_rows_removed_on_those_domains": other_removed["source"]
        .value_counts()
        .to_dict(),
    }
    log.info(
        f"Taiwan legitimate holdout: {len(held):,} .tw domains, {len(tw_legit):,} pages "
        f"removed from training (+{len(other_removed):,} rows of other sources)"
    )

    cols = [
        "url",
        "raw_url",
        "registered_domain",
        "label",
        "source",
        "has_path",
        "hosting_platform",
    ]
    df[cols].to_csv(DATASET, index=False)

    # Taiwan test set
    if TW_SCAM.exists():
        scam = clean_tw_scam(report)
        site_type = next((c for c in scam.columns if "網站性質" in c), None)
        tw = pd.concat(
            [
                pd.DataFrame(
                    {
                        "url": scam["url"],
                        "label": 1,
                        "part": "scam",
                        "source": "npa165",
                        "site_type": scam[site_type] if site_type else "",
                    }
                ),
                pd.DataFrame(
                    {
                        "url": tw_legit["url"],
                        "label": 0,
                        "part": "legit_tw",
                        "source": "commoncrawl_tw_holdout",
                        "site_type": "",
                    }
                ),
            ],
            ignore_index=True,
        )
        tw["registered_domain"] = tw["url"].map(registered_domain)
        tw["has_path"] = tw["url"].map(lambda u: bool(split_normalized(u).path))
        tw.to_csv(TW_TEST, index=False, encoding="utf-8")
        report["tw_test"] = {
            "rows": len(tw),
            "by_part": tw["part"].value_counts().to_dict(),
            "share_with_path_by_part": tw.groupby("part")["has_path"].mean().round(4).to_dict(),
            "note": "scam rows are bare domains (the source lists domains only); legitimate "
            "rows are Common Crawl pages with a path",
        }
        log.info(f"wrote Taiwan test set: {report['tw_test']['by_part']} -> {TW_TEST}")

    summary = (
        df.groupby(["source", "label"])
        .agg(
            rows=("url", "size"),
            with_path=("has_path", "mean"),
            domains=("registered_domain", "nunique"),
        )
        .reset_index()
    )
    report["label_conflicts_dropped"] = len(conflicts)
    report["missing_optional_inputs"] = missing
    report["total"] = {
        "rows": len(df),
        "phishing": int(df["label"].sum()),
        "legitimate": int((df["label"] == 0).sum()),
        "registered_domains": int(df["registered_domain"].nunique()),
    }
    report["per_source_label"] = summary.to_dict(orient="records")
    write_json(OPEN / "build_report.json", report)
    log.info(f"\n{summary.to_string(index=False)}")
    log.info(
        f"wrote {len(df):,} rows ({report['total']['registered_domains']:,} domains) to {DATASET}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
