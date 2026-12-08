"""Sample legitimate, path-bearing URLs from the Common Crawl URL index (no live crawling).

    python scripts/sample_commoncrawl.py --crawl CC-MAIN-2025-38 --domains 3000

For a seeded sample of Tranco domains (``data/raw/tranco.csv``), asks the public
CDX index (``index.commoncrawl.org``) for captured HTML pages with status 200 and
keeps at most ``--per-domain`` URLs that have a path. Only the index is queried;
no website is contacted. Requests are throttled (``--delay`` seconds).

Writes ``data/raw/commoncrawl.csv`` (``url,label=0,crawl,timestamp``).
"""

from __future__ import annotations

import argparse
import json
import random
import time

import pandas as pd
from common import RAW, USER_AGENT, make_logger

from quishguard.features.normalize import normalize_url, split_normalized

log = make_logger("cc")
INDEX = "https://index.commoncrawl.org/{crawl}-index"
SKIP_EXT = (".jpg", ".png", ".gif", ".css", ".js", ".pdf", ".svg", ".ico", ".xml", ".json")


def query(session: object, crawl: str, domain: str, limit: int) -> list[dict[str, str]]:
    params = {
        "url": f"{domain}/*",
        "output": "json",
        "filter": ["status:200", "mime:text/html"],
        "limit": str(limit),
    }
    r = session.get(INDEX.format(crawl=crawl), params=params, timeout=60)  # type: ignore[attr-defined]
    if r.status_code == 404:
        return []
    r.raise_for_status()
    return [json.loads(x) for x in r.text.splitlines() if x.strip()]


def main(argv: list[str] | None = None) -> int:
    import requests

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--crawl", required=True, help="crawl id, e.g. CC-MAIN-2025-38")
    ap.add_argument("--domains", type=int, default=3000)
    ap.add_argument("--per-domain", type=int, default=10)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    tr = pd.read_csv(RAW / "tranco.csv")
    doms = tr["url"].astype(str).tolist()
    random.Random(a.seed).shuffle(doms)
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    out: list[dict[str, str | int]] = []
    for i, d in enumerate(doms[: a.domains]):
        try:
            rows = query(s, a.crawl, d, 5 * a.per_domain)
        except Exception as e:
            log.info(f"{d}: {type(e).__name__}; backing off")
            time.sleep(10 * a.delay)
            continue
        kept = 0
        for r in rows:
            u = r.get("url", "")
            p = split_normalized(normalize_url(u)).path
            if not p or p.lower().endswith(SKIP_EXT):
                continue
            out.append(
                {"url": u, "label": 0, "crawl": a.crawl, "timestamp": r.get("timestamp", "")}
            )
            kept += 1
            if kept >= a.per_domain:
                break
        if i % 100 == 0:
            log.info(f"{i}/{a.domains} domains, {len(out):,} URLs")
        time.sleep(a.delay)
    pd.DataFrame(out).drop_duplicates("url").to_csv(RAW / "commoncrawl.csv", index=False)
    log.info(f"wrote {len(out):,} URLs to {RAW / 'commoncrawl.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
