"""Offline tests for the fetch helpers (no network, no data files)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from fetch_open_data import (
    _find_download_urls,
    mendeley_frame,
    robots_allows,
    tw165_frame,
)


def _resp(code: int, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(status_code=code, text=text)


def test_robots_5xx_is_disallow_all() -> None:
    ok, why = robots_allows("https://x.example/a.csv", get=lambda _: _resp(500))
    assert not ok and "disallow-all" in why


def test_robots_unreachable_is_disallow_all() -> None:
    def boom(_: str) -> None:
        raise ConnectionError("blocked")

    assert robots_allows("https://x.example/a.csv", get=boom)[0] is False


def test_robots_404_allows_and_rules_apply() -> None:
    assert robots_allows("https://x.example/a.csv", get=lambda _: _resp(404))[0]
    txt = "User-agent: *\nDisallow: /private/\n"
    assert robots_allows("https://x.example/a.csv", get=lambda _: _resp(200, txt))[0]
    assert not robots_allows("https://x.example/private/a.csv", get=lambda _: _resp(200, txt))[0]


def test_mendeley_frame_maps_labels() -> None:
    df = pd.DataFrame({"URL": ["a.com/x", "b.com/y"], "Type": ["phishing", "legitimate"]})
    assert mendeley_frame(df, expected_rows=None)["label"].tolist() == [1, 0]
    with pytest.raises(ValueError):
        mendeley_frame(pd.DataFrame({"URL": ["a"], "Type": ["maybe"]}), expected_rows=None)
    with pytest.raises(ValueError):
        mendeley_frame(pd.DataFrame({"link": ["a"]}), expected_rows=None)


def test_tw165_frame_picks_url_column_and_dedupes() -> None:
    df = pd.DataFrame(
        {
            "網站名稱": ["x", "y", "z"],
            "網址": ["a.tw", "a.tw", " b.com/p "],
            "統計結束日期": ["2026-10-01"] * 3,
        }
    )
    out = tw165_frame(df)
    assert out["url"].tolist() == ["a.tw", "b.com/p"]
    assert (out["url_column"] == "網址").all() and "orig_統計結束日期" in out
    with pytest.raises(ValueError):
        tw165_frame(pd.DataFrame({"name": ["x"]}))


def test_find_download_urls() -> None:
    api = {
        "result": {
            "title": "t",
            "distribution": [
                {"resourceFormat": "CSV", "resourceDownloadUrl": "https://f.example/a.csv"},
                {"resourceFormat": "JSON", "resourceDownloadUrl": "https://f.example/a.json"},
            ],
        }
    }
    assert ("CSV", "https://f.example/a.csv") in _find_download_urls(api)


# ------------------------------------------------------------------ Mendeley / 165 layouts


def test_mendeley_row_count_and_balance_are_enforced() -> None:
    n = 11_430
    df = pd.DataFrame(
        {
            "url": [f"a{i}.com/x" for i in range(n)],
            "length_url": 1,
            "status": ["phishing", "legitimate"] * (n // 2),
        }
    )
    out = mendeley_frame(df)
    assert len(out) == n and out["label"].sum() == n // 2
    with pytest.raises(ValueError, match="rows"):
        mendeley_frame(df.iloc[:-2])
    skewed = df.assign(status=["phishing"] * 6000 + ["legitimate"] * (n - 6000))
    with pytest.raises(ValueError, match="50/50"):
        mendeley_frame(skewed)


def test_mendeley_drops_index_column() -> None:
    df = pd.DataFrame(
        {"Unnamed: 0": [0, 1], "url": ["a.com/x", "b.com/y"], "status": ["phishing", "legitimate"]}
    )
    assert list(mendeley_frame(df, expected_rows=None).columns) == ["url", "label"]


def test_tw165_chinese_layout_is_domain_only() -> None:
    df = pd.DataFrame(
        {
            "民國年月": ["11510", "11510"],
            "網域": ["scam.tw", "bad.com"],
            "網站性質": ["假投資", "假投資"],
            "法律依據": ["x", "x"],
            "聲請單位": ["y", "y"],
        }
    )
    out = tw165_frame(df)
    assert (out["url_kind"] == "domain").all() and out["url"].tolist() == ["scam.tw", "bad.com"]
    assert "orig_民國年月" in out and "orig_網站性質" in out


def test_tw165_english_layout_is_url() -> None:
    df = pd.DataFrame({"WEBURL": ["https://scam.tw/a"], "DATE": ["2026-11"]})
    out = tw165_frame(df)
    assert out["url_kind"].tolist() == ["url"] and out["url_column"].tolist() == ["WEBURL"]


# ------------------------------------------------------------------ Common Crawl bulk index


def test_cluster_idx_and_block_choice() -> None:
    from sample_commoncrawl import choose_blocks, parse_cluster_idx

    lines = [f"tw,com,shop{i})/ 2026\tcdx-00001.gz\t{i * 100}\t100\t{i}" for i in range(50)]
    lines += [f"com,site{i})/ 2026\tcdx-00002.gz\t{i * 100}\t100\t{i}" for i in range(500)]
    lines += ["garbage line"]
    blocks = list(parse_cluster_idx(lines))
    assert len(blocks) == 550 and blocks[0].offset == 0 and blocks[1].offset == 100
    pick = choose_blocks(blocks, 10, 20, seed=0)
    assert sum(b.surt.startswith("tw,") for b in pick) == 10 and len(pick) == 30
    assert pick == choose_blocks(blocks, 10, 20, seed=0)


def test_cdx_block_parsing_and_filters() -> None:
    import gzip
    import json

    from sample_commoncrawl import cap_rows, keep_record, parse_cdx_block

    recs = [
        {"url": "https://bank.com.tw/login", "status": "200", "mime-detected": "text/html"},
        {"url": "https://bank.com.tw/", "status": "200", "mime": "text/html"},  # no path
        {"url": "https://bank.com.tw/a.css", "status": "200", "mime": "text/css"},
        {"url": "https://bank.com.tw/x", "status": "301", "mime": "text/html"},
        {"url": "https://me.github.io/page", "status": "200", "mime": "text/html"},  # platform
    ]
    body = "\n".join(f"tw,com,bank)/ 20261101000000 {json.dumps(r)}" for r in recs)
    got = [keep_record(r) for r in parse_cdx_block(gzip.compress(body.encode()))]
    assert got == ["https://bank.com.tw/login", None, None, None, None]
    rows = [{"url": f"https://a.com/p{i}"} for i in range(150)] + [{"url": "https://b.tw/x"}]
    capped = cap_rows(rows, per_domain=100, max_rows=10_000, seed=0)
    assert capped.groupby("registered_domain").size().to_dict() == {"a.com": 100, "b.tw": 1}


def test_commoncrawl_rejects_placeholder_crawl_id() -> None:
    from sample_commoncrawl import main

    assert main(["--crawl", "CC-MAIN-YYYY-WW"]) == 2


# ------------------------------------------------------------------ build helpers


def test_error_pages_and_site_keys() -> None:
    from build_dataset import is_error_page, site_key

    from quishguard.features.normalize import normalize_url

    for u in [
        "https://a.gov.tw/Error.html?aspxerrorpath=/x",
        "https://a.tw/404",
        "https://a.tw/page/NotFound",
        "https://a.tw/x?msg=ERROR",
    ]:
        assert is_error_page(normalize_url(u)), u
    # the rule is plain substring matching, so an ID containing "404" is dropped too
    assert is_error_page(normalize_url("https://a.tw/products/14040"))
    assert not is_error_page(normalize_url("https://a.tw/news/2026"))
    assert site_key("https://shop.example.com.tw/x") == "example.com.tw"
    assert site_key("evil.github.io") == "evil.github.io"  # platform-aware


def test_tw_holdout_is_seeded_and_domain_level() -> None:
    from build_dataset import tw_holdout_domains

    df = pd.DataFrame(
        {
            "source": ["commoncrawl"] * 30 + ["tranco"] * 5,
            "registered_domain": [f"d{i % 10}.com.tw" for i in range(30)]
            + [f"t{i}.com" for i in range(5)],
        }
    )
    h = tw_holdout_domains(df, 0.2, seed=0)
    assert len(h) == 2 and h == tw_holdout_domains(df, 0.2, seed=0)
    assert all(d.endswith(".tw") for d in h)
