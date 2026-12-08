"""Download the open URL sources into ``data/raw/`` (run on your own machine).

    python scripts/fetch_open_data.py            # all automatic sources
    python scripts/fetch_open_data.py tranco     # one source

Automatic sources (each saved as ``data/raw/<name>.csv`` with columns ``url,label``;
label 1 = phishing, 0 = legitimate):

=============  =====  =========================================================
name           label  where
=============  =====  =========================================================
phishtank      1      PhishTank verified-online CSV (research use; see their terms)
openphish      1      OpenPhish community feed (non-commercial use only)
phiusiil       0/1    PhiUSIIL Phishing URL Dataset, UCI ML Repository id 967 (CC BY 4.0)
tranco         0      Tranco top-1M list (domains only -> bare URLs)
=============  =====  =========================================================

Manual sources (place the files yourself; see ``data/README.md``):

- ``data/raw/mendeley.csv`` (``url,label``): Mendeley phishing/legitimate URL dataset
  used as the domain-disjoint holdout;
- ``data/raw/commoncrawl.csv`` (``url``, label 0): legitimate path-bearing pages, e.g.
  from ``scripts/sample_commoncrawl.py``;
- ``data/manual/tw_scam.csv`` and ``data/manual/tw_login_verified.csv``: Taiwan test sets.

Record the download date and the terms you accepted in ``data/SOURCES.md``.
Licences differ per source: check them before any commercial use.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from datetime import UTC, datetime

import pandas as pd
from common import RAW, USER_AGENT, make_logger

log = make_logger("fetch")

URLS = {
    "phishtank": "https://data.phishtank.com/data/online-valid.csv",
    "openphish": "https://openphish.com/feed.txt",
    "phiusiil": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
    "tranco": "https://tranco-list.eu/top-1m.csv.zip",
}


def _get(url: str) -> bytes:
    import requests

    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=300)
    r.raise_for_status()
    return r.content


def phishtank() -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(_get(URLS["phishtank"])), dtype=str)
    out = pd.DataFrame({"url": df["url"], "label": 1})
    if "submission_time" in df:
        out["observed_at"] = df["submission_time"]
    return out


def openphish() -> pd.DataFrame:
    lines = _get(URLS["openphish"]).decode("utf-8", "replace").splitlines()
    return pd.DataFrame({"url": [x.strip() for x in lines if x.strip()], "label": 1})


def phiusiil() -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(_get(URLS["phiusiil"]))) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(z.open(name), usecols=["URL", "label"], dtype={"URL": str})
    # PhiUSIIL convention: label 1 = legitimate, 0 = phishing -> flip to ours
    return pd.DataFrame({"url": df["URL"], "label": 1 - df["label"].astype(int)})


def tranco() -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(_get(URLS["tranco"]))) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=["rank", "domain"])
    return pd.DataFrame({"url": df["domain"], "label": 0, "rank": df["rank"]})


FETCHERS = {"phishtank": phishtank, "openphish": openphish, "phiusiil": phiusiil, "tranco": tranco}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sources", nargs="*", default=list(FETCHERS), choices=list(FETCHERS))
    a = ap.parse_args(argv)
    RAW.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
    failed = []
    for name in a.sources:
        try:
            df = FETCHERS[name]()
        except Exception as e:
            log.info(f"{name}: FAILED ({type(e).__name__}: {e})")
            failed.append(name)
            continue
        df["fetched_at"] = stamp
        df.to_csv(RAW / f"{name}.csv", index=False)
        log.info(f"{name}: {len(df):,} rows -> {RAW / (name + '.csv')}")
    for f in ("mendeley.csv", "commoncrawl.csv"):
        if not (RAW / f).exists():
            log.info(f"manual source missing: data/raw/{f} (see data/README.md)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
