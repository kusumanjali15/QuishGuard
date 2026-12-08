"""Build ``data/open/urls_labeled.csv`` from the raw sources (no network).

    python scripts/build_dataset.py [--tranco-cap 100000]

Steps, per source file ``data/raw/<source>.csv`` (``url,label``):

1. normalise (``normalize_url``: scheme, ``www.``, port, fragment and tracking
   parameters removed) and drop rows that normalise to nothing;
2. de-duplicate on the normalised URL; drop URLs that occur with **both** labels
   (across all sources) as label conflicts;
3. add ``registered_domain`` (public suffix list), ``has_path`` and
   ``hosting_platform`` (registered under a private / hosting-platform suffix);
4. Tranco gives bare domains only: a seeded sample of ``--tranco-cap`` rows is kept
   so it does not swamp the path-bearing legitimate sources.

Output columns: ``url`` (normalised), ``raw_url``, ``registered_domain``, ``label``,
``source``, ``has_path``, ``hosting_platform``. A per-source summary is written to
``data/open/build_report.json``.
"""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd
import tldextract
from common import DATASET, OPEN, RAW, make_logger, write_json

from quishguard.features.lexical import is_ip_host, registered_domain
from quishguard.features.normalize import normalize_url, split_normalized

log = make_logger("build")
SOURCES = ("phishtank", "openphish", "phiusiil", "mendeley", "tranco", "commoncrawl")
_PSL = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)


def hosting_platform(host: str) -> bool:
    return bool(host) and not is_ip_host(host) and bool(_PSL(host).is_private)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tranco-cap", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    parts: list[pd.DataFrame] = []
    report: dict[str, Any] = {}
    for src in SOURCES:
        p = RAW / f"{src}.csv"
        if not p.exists():
            log.info(f"{src}: missing ({p}), skipped")
            continue
        df = pd.read_csv(p, dtype={"url": str}, usecols=lambda c: c in ("url", "label"))
        n0 = len(df)
        df = df.dropna(subset=["url"])
        df["raw_url"] = df["url"]
        df["url"] = df["url"].map(normalize_url)
        df = df[df["url"] != ""]
        df["label"] = df["label"].astype(int)
        df = df.drop_duplicates(["url", "label"])
        if src == "tranco" and len(df) > a.tranco_cap:
            df = df.sample(a.tranco_cap, random_state=a.seed)
        df["source"] = src
        parts.append(df)
        report[src] = {"raw_rows": n0, "kept_after_normalise_dedupe": len(df)}
        log.info(f"{src}: {n0:,} raw -> {len(df):,}")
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
    cols = [
        "url",
        "raw_url",
        "registered_domain",
        "label",
        "source",
        "has_path",
        "hosting_platform",
    ]
    OPEN.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(DATASET, index=False)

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
    report["total"] = {
        "rows": len(df),
        "phishing": int(df["label"].sum()),
        "legitimate": int((df["label"] == 0).sum()),
    }
    report["per_source_label"] = summary.to_dict(orient="records")
    write_json(OPEN / "build_report.json", report)
    log.info(f"\n{summary.to_string(index=False)}")
    log.info(f"wrote {len(df):,} rows to {DATASET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
