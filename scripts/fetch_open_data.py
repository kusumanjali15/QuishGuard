"""Download the open URL sources (run on your own machine).

    python scripts/fetch_open_data.py                       # every automatic source
    python scripts/fetch_open_data.py tranco tw165          # some of them
    python scripts/fetch_open_data.py mendeley --mendeley-url <direct file link>
    python scripts/fetch_open_data.py tw165 --tw165-file <file you downloaded>

Before downloading from a host, its ``robots.txt`` is read. An HTTP 5xx or an
unreachable ``robots.txt`` counts as **disallow all**, so that source is skipped
and reported, not worked around. Nothing is retried through another route.

=============  =====  ==============================================================
name           label  output / where
=============  =====  ==============================================================
phishtank      1      data/raw/phishtank.csv  PhishTank verified-online CSV
openphish      1      data/raw/openphish.csv  OpenPhish community feed (non-commercial)
phiusiil       0/1    data/raw/phiusiil.csv   UCI ML Repository id 967 (CC BY 4.0)
tranco         0      data/raw/tranco.csv     Tranco top-1M (domains only -> bare URLs)
mendeley       0/1    data/raw/mendeley.csv   the holdout: Hannousse & Yahiouche, Mendeley
                                              Data c2gw7fy2j4 (11,430 URLs, 50/50); needs
                                              ``--mendeley-file`` (or ``--mendeley-url``)
tw165          1      data/manual/tw_scam.csv data.gov.tw dataset 176455 (National Police
                                              Agency 165 scam domains), Taiwan test set;
                                              ``--tw165-file`` for a browser download
=============  =====  ==============================================================

Every successful fetch is appended to ``data/raw/fetch_log.jsonl`` (source, URL,
time, rows, SHA-256). The data.gov.tw step also records the dataset title and
licence shown by the API, so you can check that 176455 is the dataset you expect.
Record the terms you accept in ``data/SOURCES.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import pandas as pd
from common import MANUAL, RAW, TW_SCAM, USER_AGENT, make_logger

log = make_logger("fetch")

URLS = {
    "phishtank": "https://data.phishtank.com/data/online-valid.csv",
    "openphish": "https://openphish.com/feed.txt",
    "phiusiil": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
    "tranco": "https://tranco-list.eu/top-1m.csv.zip",
}
TW165_DATASET = "176455"
TW165_API = "https://data.gov.tw/api/v2/rest/dataset/{id}"
# Two published layouts: the Chinese page (民國年月, 網域, 網站性質, 法律依據, 聲請單位: a domain,
# no URL) and the English page (WEBURL ...). Full-URL columns are tried first, domains last.
TW165_URL_COLUMNS = (
    "WEBURL",
    "WebURL",
    "weburl",
    "網址",
    "偽冒網址",
    "涉詐網址",
    "網站網址",
    "url",
    "URL",
)
TW165_DOMAIN_COLUMNS = ("網域", "網域名稱", "DOMAIN", "Domain", "domain")


class FetchRefused(RuntimeError):
    """robots.txt (or its absence through a server error) forbids the download."""


# ------------------------------------------------------------------ http + robots


def robots_allows(url: str, get: Callable[[str], Any] | None = None) -> tuple[bool, str]:
    """Whether ``robots.txt`` allows ``url`` for our User-Agent, with the reason.

    5xx or a network error -> disallow all; 4xx -> allow all (no robots.txt);
    200 -> parse it.
    """
    parts = urlsplit(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    try:
        r = (get or _session_get)(robots_url)
    except Exception as e:
        return False, f"robots.txt unreachable ({type(e).__name__}); treated as disallow-all"
    code = int(r.status_code)
    if code >= 500:
        return False, f"robots.txt returned HTTP {code}; treated as disallow-all"
    if code >= 400:
        return True, f"no robots.txt (HTTP {code})"
    rp = RobotFileParser()
    rp.parse(r.text.splitlines())
    ok = rp.can_fetch(USER_AGENT, url)
    return ok, "allowed by robots.txt" if ok else "disallowed by robots.txt"


def _session_get(url: str) -> Any:
    import requests

    return requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)


def _get(url: str) -> bytes:
    ok, why = robots_allows(url)
    if not ok:
        raise FetchRefused(f"{urlsplit(url).netloc}: {why}")
    import requests

    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=300)
    r.raise_for_status()
    return bytes(r.content)


# ------------------------------------------------------------------ sources


def phishtank(a: argparse.Namespace) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(_get(URLS["phishtank"])), dtype=str)
    out = pd.DataFrame({"url": df["url"], "label": 1})
    if "submission_time" in df:
        out["observed_at"] = df["submission_time"]
    return out


def openphish(a: argparse.Namespace) -> pd.DataFrame:
    lines = _get(URLS["openphish"]).decode("utf-8", "replace").splitlines()
    return pd.DataFrame({"url": [x.strip() for x in lines if x.strip()], "label": 1})


def phiusiil(a: argparse.Namespace) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(_get(URLS["phiusiil"]))) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(z.open(name), usecols=["URL", "label"], dtype={"URL": str})
    # PhiUSIIL convention: label 1 = legitimate, 0 = phishing -> flip to ours
    return pd.DataFrame({"url": df["URL"], "label": 1 - df["label"].astype(int)})


def tranco(a: argparse.Namespace) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(_get(URLS["tranco"]))) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=["rank", "domain"])
    return pd.DataFrame({"url": df["domain"], "label": 0, "rank": df["rank"]})


MENDELEY_DATASET = "c2gw7fy2j4"  # Hannousse & Yahiouche, "Web page phishing detection" (2020)
MENDELEY_ROWS = 11_430


def mendeley_frame(df: pd.DataFrame, expected_rows: int | None = MENDELEY_ROWS) -> pd.DataFrame:
    """Map the Mendeley file to ``url,label`` (1 = phishing). Fails loudly on any surprise.

    The file has one row per URL (the URL works as the row index; a separate index
    column, if present, is dropped), 87 feature columns we do not use, and the label
    column ``status`` with values ``phishing`` / ``legitimate``. With ``expected_rows``
    set, the row count must match exactly and the classes must be exactly 50/50.
    """
    df = df.loc[:, [c for c in df.columns if str(c).strip() and not str(c).startswith("Unnamed")]]
    cols = {str(c).lower().strip(): c for c in df.columns}
    ucol = next((cols[c] for c in ("url", "urls") if c in cols), None)
    lcol = next((cols[c] for c in ("status", "label", "type", "class") if c in cols), None)
    if ucol is None or lcol is None:
        raise ValueError(f"cannot find url/status columns in {list(df.columns)[:12]}...")
    raw = df[lcol].astype(str).str.strip().str.lower()
    words = {"phishing": 1, "legitimate": 0}
    lab = raw.map(words)
    if lab.isna().any():
        bad = sorted(raw[lab.isna()].unique())[:10]
        raise ValueError(f"unknown label values in column {lcol!r}: {bad}")
    out = pd.DataFrame({"url": df[ucol].astype(str).str.strip(), "label": lab.astype(int)})
    if expected_rows is not None:
        n, n1 = len(out), int(out["label"].sum())
        if n != expected_rows:
            raise ValueError(f"Mendeley file has {n:,} rows, expected {expected_rows:,}")
        if 2 * n1 != n:
            raise ValueError(f"Mendeley classes are not 50/50: {n1:,} phishing of {n:,}")
    return out


def _read_table(data: bytes, name: str) -> pd.DataFrame:
    n = name.lower()
    if n.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            inner = next(x for x in z.namelist() if x.lower().endswith((".csv", ".json", ".xlsx")))
            return _read_table(z.read(inner), inner)
    if n.endswith(".json"):
        obj = json.loads(data.decode("utf-8-sig"))
        return pd.DataFrame(obj if isinstance(obj, list) else obj.get("data", obj))
    if n.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(data), dtype=str)
    try:
        return pd.read_csv(io.BytesIO(data), dtype=str, encoding="utf-8-sig")
    except UnicodeDecodeError:  # some data.gov.tw files are Big5 (cp950)
        return pd.read_csv(io.BytesIO(data), dtype=str, encoding="cp950")


def mendeley(a: argparse.Namespace) -> pd.DataFrame:
    if a.mendeley_file:
        p = Path(a.mendeley_file)
        return mendeley_frame(_read_table(p.read_bytes(), p.name))
    if not a.mendeley_url:
        raise FetchRefused(
            f"needs --mendeley-file (download dataset {MENDELEY_DATASET} from data.mendeley.com "
            "in your browser) or --mendeley-url"
        )
    return mendeley_frame(_read_table(_get(a.mendeley_url), urlsplit(a.mendeley_url).path))


def _find_download_urls(obj: Any) -> list[tuple[str, str]]:
    """(format, url) pairs anywhere in the data.gov.tw API answer."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        url = next(
            (
                v
                for k, v in obj.items()
                if "download" in k.lower() and isinstance(v, str) and v.startswith("http")
            ),
            None,
        )
        if url:
            fmt = next((str(v) for k, v in obj.items() if "format" in k.lower()), "")
            out.append((fmt.upper(), url))
        for v in obj.values():
            out += _find_download_urls(v)
    elif isinstance(obj, list):
        for v in obj:
            out += _find_download_urls(v)
    return out


def tw165_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Taiwan scam rows as ``url,source,url_column,url_kind``; domains are kept bare.

    ``url_kind`` is ``url`` when the column holds full URLs and ``domain`` when it holds
    domain names only: those rows stay bare domains (no path is invented).
    """
    df = df.rename(columns=lambda c: str(c).strip().lstrip("\ufeff"))
    col = next((c for c in TW165_URL_COLUMNS if c in df.columns), None)
    kind = "url"
    if col is None:
        col = next((c for c in TW165_DOMAIN_COLUMNS if c in df.columns), None)
        kind = "domain"
    if col is None:
        raise ValueError(f"no URL or domain column among {list(df.columns)}")
    vals = df[col].astype(str).str.strip()
    out = pd.DataFrame(
        {"url": vals, "source": f"npa165_{TW165_DATASET}", "url_column": col, "url_kind": kind}
    )
    for c in df.columns:
        if c != col and any(k in c for k in ("日期", "年月", "網站性質", "date", "Date", "DATE")):
            out[f"orig_{c}"] = df[c].to_numpy()
    out = out[(out["url"] != "") & (out["url"].str.lower() != "nan")]
    return out.drop_duplicates("url").reset_index(drop=True)


def tw165(a: argparse.Namespace) -> pd.DataFrame:
    meta: dict[str, Any] = {"dataset": TW165_DATASET}
    if a.tw165_file:
        p = Path(a.tw165_file)
        df = _read_table(p.read_bytes(), p.name)
        meta["file"] = str(p)
    else:
        api = TW165_API.format(id=TW165_DATASET)
        info = json.loads(_get(api).decode("utf-8-sig"))
        res = info.get("result", info) if isinstance(info, dict) else {}
        meta["title"] = res.get("title") if isinstance(res, dict) else None
        meta["license"] = res.get("license") if isinstance(res, dict) else None
        dls = _find_download_urls(info)
        pick = next((u for f, u in dls if "CSV" in f), None) or next(
            (u for f, u in dls if "JSON" in f), None
        )
        if pick is None:
            raise ValueError(f"no CSV/JSON download in the API answer (found {dls[:5]})")
        meta["download_url"] = pick
        data = _get(pick)
        ext = ".json" if pick.lower().endswith(".json") else ".csv"
        (RAW / f"tw165_{TW165_DATASET}{ext}").write_bytes(data)
        df = _read_table(data, pick)
        log.info(f"tw165: data.gov.tw title {meta['title']!r}, licence {meta['license']!r}")
        log.info("tw165: CHECK that this title is the 165 scam-domain dataset you expect")
    out = tw165_frame(df)
    meta["url_column"] = str(out["url_column"].iloc[0]) if len(out) else None
    meta["url_kind"] = str(out["url_kind"].iloc[0]) if len(out) else None
    meta["rows"] = len(out)
    if meta["url_kind"] == "domain":
        log.info("tw165: the file lists domains only; rows are stored as bare domains")
    MANUAL.mkdir(parents=True, exist_ok=True)
    out.to_csv(TW_SCAM, index=False, encoding="utf-8")
    (RAW / f"tw165_{TW165_DATASET}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return out.assign(label=1)


FETCHERS: dict[str, Callable[[argparse.Namespace], pd.DataFrame]] = {
    "phishtank": phishtank,
    "openphish": openphish,
    "phiusiil": phiusiil,
    "tranco": tranco,
    "mendeley": mendeley,
    "tw165": tw165,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sources", nargs="*", default=list(FETCHERS), choices=list(FETCHERS))
    ap.add_argument("--mendeley-url", default=None)
    ap.add_argument("--mendeley-file", default=None)
    ap.add_argument("--tw165-file", default=None)
    a = ap.parse_args(argv)
    RAW.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
    failed: list[str] = []
    for name in a.sources:
        try:
            df = FETCHERS[name](a)
        except Exception as e:
            log.info(f"{name}: FAILED ({type(e).__name__}: {e})")
            failed.append(name)
            continue
        if name == "tw165":
            path = TW_SCAM
        else:
            path = RAW / f"{name}.csv"
            df.assign(fetched_at=stamp).to_csv(path, index=False)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with (RAW / "fetch_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "source": name,
                        "url": URLS.get(name),
                        "fetched_at": stamp,
                        "rows": len(df),
                        "file": path.name,
                        "sha256": digest,
                    }
                )
                + "\n"
            )
        log.info(f"{name}: {len(df):,} rows -> {path}")
    if failed:
        log.info(f"FAILED: {', '.join(failed)} (not retried; see the reasons above)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
