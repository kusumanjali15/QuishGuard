"""Sample legitimate, path-bearing URLs from Common Crawl's published bulk index files.

    python scripts/sample_commoncrawl.py --crawl CC-MAIN-YYYY-WW [--tw-blocks 120]

Access rule (your decision of 2026-10-19): only the bulk-access
routes that Common Crawl's Get Started page documents are used, here HTTPS downloads
from ``data.commoncrawl.org``. That host's robots.txt is disallow-all; the decision
overrides it for these documented download files only. The CDX API at
``index.commoncrawl.org`` is **not** used. No website is contacted.

How it works (one crawl, bounded):

1. Download that crawl's ``cluster.idx`` (the index of the index, ~100-200 MB, streamed).
   Each line names one block of ~3,000 index records: its first SURT key, the
   ``cdx-NNNNN.gz`` file, the byte offset and the length.
2. Choose blocks with a seed: up to ``--tw-blocks`` blocks whose SURT starts with
   ``tw,`` (``.tw`` domains, preferred) and ``--other-blocks`` from everything else.
3. Fetch only those blocks with HTTP Range requests (each is a separate gzip member,
   usually 150-300 KB) and keep records with status 200, an HTML MIME type and a path.
4. Drop hosting-platform hosts (public-suffix private section), non-page file types and
   any registered domain that appears in the phishing files in ``data/raw/``.
5. Cap at ``--per-domain`` URLs per registered domain (seeded) and ``--max-rows`` overall.

Writes ``data/raw/commoncrawl.csv`` (``url,label=0,crawl,timestamp``) and
``data/raw/commoncrawl_meta.json``. Look up the newest crawl ID (``CC-MAIN-YYYY-WW``)
on commoncrawl.org in your browser.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from common import RAW, USER_AGENT, make_logger

from quishguard.features.lexical import is_ip_host, registered_domain
from quishguard.features.normalize import normalize_url, split_normalized

log = make_logger("cc")
BASE = "https://data.commoncrawl.org/cc-index/collections/{crawl}/indexes/"
SKIP_EXT = (
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".css",
    ".js",
    ".pdf",
    ".svg",
    ".ico",
    ".xml",
    ".json",
    ".txt",
    ".zip",
    ".mp4",
    ".mp3",
    ".woff",
    ".woff2",
    ".webp",
)
HTML_MIME = ("text/html", "application/xhtml+xml")
PHISHING_FILES = ("phishtank.csv", "openphish.csv", "phiusiil.csv", "mendeley.csv")


@dataclass(frozen=True)
class Block:
    surt: str
    file: str
    offset: int
    length: int


def parse_cluster_idx(lines: Iterable[str]) -> Iterator[Block]:
    """``<surt> <timestamp>\\t<cdx file>\\t<offset>\\t<length>\\t<seq>`` per line."""
    for line in lines:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 4:
            continue
        try:
            yield Block(parts[0].split(" ", 1)[0], parts[1], int(parts[2]), int(parts[3]))
        except ValueError:
            continue


def choose_blocks(blocks: Iterable[Block], n_tw: int, n_other: int, seed: int) -> list[Block]:
    """Seeded reservoir samples: ``n_tw`` blocks starting in ``tw,``, ``n_other`` others."""
    rng = random.Random(seed)
    res: dict[bool, list[Block]] = {True: [], False: []}
    seen = {True: 0, False: 0}
    want = {True: n_tw, False: n_other}
    for b in blocks:
        k = b.surt.startswith("tw,")
        seen[k] += 1
        if len(res[k]) < want[k]:
            res[k].append(b)
        else:
            j = rng.randrange(seen[k])
            if j < want[k]:
                res[k][j] = b
    return res[True] + res[False]


def parse_cdx_block(data: bytes) -> Iterator[dict[str, Any]]:
    """Records of one gzip block: ``<surt> <timestamp> <json>`` per line."""
    for line in gzip.decompress(data).decode("utf-8", "replace").splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3:
            try:
                rec = json.loads(parts[2])
            except json.JSONDecodeError:
                continue
            rec["timestamp"] = parts[1]
            yield rec


def keep_record(rec: dict[str, Any]) -> str | None:
    """The URL if it is a 200 HTML page with a path on a non-platform host, else None."""
    if str(rec.get("status")) != "200":
        return None
    mime = str(rec.get("mime-detected") or rec.get("mime") or "").lower()
    if not mime.startswith(HTML_MIME):
        return None
    url = str(rec.get("url", ""))
    if not url.lower().startswith(("http://", "https://")):
        return None
    p = split_normalized(normalize_url(url))
    if not p.path or p.path.lower().endswith(SKIP_EXT) or "robots.txt" in p.path.lower():
        return None
    if not p.host or is_ip_host(p.host) or _is_platform(p.host):
        return None
    return url


def _is_platform(host: str) -> bool:
    import tldextract

    global _PSL
    if _PSL is None:
        _PSL = tldextract.TLDExtract(
            suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
        )
    return bool(_PSL(host).is_private)


_PSL: Any = None


def cap_rows(rows: list[dict[str, Any]], per_domain: int, max_rows: int, seed: int) -> pd.DataFrame:
    df = pd.DataFrame(rows).drop_duplicates("url")
    if df.empty:
        return df
    df["registered_domain"] = df["url"].map(registered_domain)
    df = df.sample(frac=1.0, random_state=seed)
    df = df[df.groupby("registered_domain").cumcount() < per_domain]
    return df.head(max_rows).reset_index(drop=True)


def phishing_domains() -> set[str]:
    out: set[str] = set()
    for f in PHISHING_FILES:
        p = RAW / f
        if p.exists():
            d = pd.read_csv(p, usecols=["url", "label"], dtype={"url": str})
            out |= set(d.loc[d["label"] == 1, "url"].dropna().map(registered_domain))
    return out


def main(argv: list[str] | None = None) -> int:
    import requests

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crawl", required=True, help="crawl id, e.g. CC-MAIN-2026-47")
    ap.add_argument("--tw-blocks", type=int, default=120)
    ap.add_argument("--other-blocks", type=int, default=120)
    ap.add_argument("--per-domain", type=int, default=100)
    ap.add_argument("--max-rows", type=int, default=30_000)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between block requests")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"CC-MAIN-\d{4}-\d{2}", a.crawl):
        log.info(f"FAILED: --crawl must look like CC-MAIN-2026-47, got {a.crawl!r}")
        return 2
    base = BASE.format(crawl=a.crawl)
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    t0 = time.time()

    log.info(f"streaming {base}cluster.idx ...")
    try:
        with s.get(base + "cluster.idx", stream=True, timeout=120) as r:
            if r.status_code == 404:
                log.info(f"FAILED: no index for crawl {a.crawl!r} (HTTP 404); check the crawl ID")
                return 2
            r.raise_for_status()
            lines = (x.decode("utf-8", "replace") for x in r.iter_lines() if x)
            blocks = choose_blocks(parse_cluster_idx(lines), a.tw_blocks, a.other_blocks, a.seed)
    except requests.RequestException as e:
        reason = "DNS lookup failed" if "NameResolution" in repr(e) else type(e).__name__
        log.info(f"FAILED: cannot reach data.commoncrawl.org ({reason}); not retried")
        return 1
    n_tw = sum(b.surt.startswith("tw,") for b in blocks)
    log.info(f"chose {len(blocks)} blocks ({n_tw} .tw) in {time.time() - t0:.0f} s")

    rows: list[dict[str, Any]] = []
    for i, b in enumerate(blocks):
        rng = f"bytes={b.offset}-{b.offset + b.length - 1}"
        try:
            r = s.get(base + b.file, headers={"Range": rng}, timeout=120)
            r.raise_for_status()
            if r.status_code != 206:
                raise RuntimeError(f"expected HTTP 206 for a range request, got {r.status_code}")
            recs = list(parse_cdx_block(r.content))
        except Exception as e:
            log.info(f"block {i}: {type(e).__name__}: {e}; skipped, backing off")
            time.sleep(10 * a.delay)
            continue
        for rec in recs:
            u = keep_record(rec)
            if u:
                rows.append(
                    {
                        "url": u,
                        "label": 0,
                        "crawl": a.crawl,
                        "timestamp": rec["timestamp"],
                        "tw_block": b.surt.startswith("tw,"),
                    }
                )
        if (i + 1) % 20 == 0:
            log.info(f"{i + 1}/{len(blocks)} blocks, {len(rows):,} candidate URLs")
        time.sleep(a.delay)

    df = cap_rows(rows, a.per_domain, a.max_rows, a.seed)
    phish = phishing_domains()
    n_before = len(df)
    if len(df) and phish:
        df = df[~df["registered_domain"].isin(phish)]
    meta = {
        "crawl": a.crawl,
        "access": "data.commoncrawl.org bulk index files (cluster.idx + "
        "range requests); CDX API not used; decision 2026-10-19",
        "fetched_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
        "blocks": len(blocks),
        "tw_blocks": n_tw,
        "candidates": len(rows),
        "after_cap": n_before,
        "dropped_phishing_domains": n_before - len(df),
        "rows": len(df),
        "domains": int(df["registered_domain"].nunique()) if len(df) else 0,
        "per_domain_cap": a.per_domain,
        "seed": a.seed,
    }
    if len(df):
        tw = df["registered_domain"].str.endswith(".tw")
        meta["share_tw_domains"] = float(tw.mean())
        df[["url", "label", "crawl", "timestamp"]].to_csv(RAW / "commoncrawl.csv", index=False)
    (RAW / "commoncrawl_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log.info(json.dumps(meta))
    return 0 if len(df) else 1


if __name__ == "__main__":
    raise SystemExit(main())
