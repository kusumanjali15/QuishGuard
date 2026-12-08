from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from quishguard.allowlist import Allowlist, AllowlistError
from quishguard.features.lexical import MAIN_FEATURES, feature_spec_tag, features_frame
from quishguard.model.shipped import CARD_FILE, MODEL_FILE, sha256_file
from quishguard.model.stage1 import (
    cap_per_group,
    domain_folds,
    stratum_class_weights,
    threshold_at_fpr,
)
from quishguard.result import Layer, ScanStatus
from quishguard.scan import MAX_PAYLOAD_CHARS, Scanner
from quishguard.twqr.synthetic import make_set

# ------------------------------------------------------------------ allowlist


@pytest.fixture
def al() -> Allowlist:
    a = Allowlist()
    a.add("bank.com.tw", "bank", "Example Bank")
    a.add("moi.gov.tw", "government")
    return a


@pytest.mark.parametrize(
    "url",
    [
        "https://bank.com.tw/login",
        "https://www.bank.com.tw/",
        "ebank.BANK.com.tw:443/a",
        "BANK.COM.TW",
    ],
)
def test_allowlist_matches(al: Allowlist, url: str) -> None:
    assert al.match(url) is not None


@pytest.mark.parametrize(
    "url",
    [
        "https://bank.com.tw.evil.com/login",
        "https://bank-secure.com/",
        "https://bankcom.tw/",
        "https://bank.com.tw@evil.com/",
        "https://evil.com/bank.com.tw",
        "https://xbank.com.tw/",
        "http://1.2.3.4/",
        "",
    ],
)
def test_allowlist_rejects_lookalikes(al: Allowlist, url: str) -> None:
    assert al.match(url) is None


def test_allowlist_refuses_bad_entries() -> None:
    a = Allowlist()
    for bad in ["foo.github.io", "sub.bank.com.tw", "1.2.3.4", "com.tw", ""]:
        with pytest.raises(AllowlistError):
            a.add(bad)


def test_allowlist_csv(tmp_path: Path) -> None:
    p = tmp_path / "al.csv"
    p.write_text("domain,category,name\nbank.com.tw,bank,B\n", encoding="utf-8")
    assert len(Allowlist.from_csv(p)) == 1
    assert len(Allowlist.from_csv(tmp_path / "missing.csv")) == 0


# ------------------------------------------------------------------ training helpers


def test_cap_and_weights() -> None:
    keys = pd.Series(["a"] * 10 + ["b"] * 3)
    keep = cap_per_group(keys, 4, seed=0)
    assert keep[:10].sum() == 4 and keep[10:].sum() == 3
    w = stratum_class_weights([1, 1, 1, 0, 1, 0], [1, 1, 1, 1, 0, 0])
    assert w[:3].sum() == pytest.approx(w[3])
    assert w[4] == pytest.approx(w[5])


def test_domain_folds_no_leak() -> None:
    d = pd.Series([f"d{i % 37}" for i in range(500)])
    f = domain_folds(d, 5, seed=0)
    assert pd.DataFrame({"d": d, "f": f}).groupby("d")["f"].nunique().max() == 1
    assert set(f) == set(range(5))


def test_threshold_at_fpr() -> None:
    legit = np.arange(1000) / 1000
    t = threshold_at_fpr(legit, 0.01)
    assert (legit > t).mean() <= 0.01
    assert (legit > t).mean() == pytest.approx(0.01)


# ------------------------------------------------------------------ scan


def _tiny_model(dirpath: Path) -> Path:
    rng = np.random.default_rng(0)
    phish = [
        f"http://secure-login-{i}.verify-account{rng.integers(99)}.xyz/update/pay?id={i}"
        for i in range(200)
    ]
    legit = [f"https://site{i}.com/about" for i in range(200)]
    x = features_frame(phish + legit)
    y = np.r_[np.ones(200), np.zeros(200)]
    b = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 4, "min_data_in_leaf": 5},
        lgb.Dataset(x, y),
        num_boost_round=20,
    )
    mf = dirpath / MODEL_FILE
    b.save_model(str(mf))
    th = {"suspicious": 0.5, "malicious": 0.9}
    card = {
        "feature_spec": feature_spec_tag(),
        "model_sha256": sha256_file(mf),
        "features": list(MAIN_FEATURES),
        "thresholds": {"path": th, "bare": th},
        "calibration": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
    }
    (dirpath / CARD_FILE).write_text(json.dumps(card), encoding="utf-8")
    return dirpath


@pytest.fixture
def scanner(tmp_path: Path, al: Allowlist) -> Scanner:
    return Scanner(_tiny_model(tmp_path), allowlist=al)


def test_scan_layers(scanner: Scanner) -> None:
    r = scanner.scan("https://bank.com.tw/login")
    assert (r.status, r.layer) == (ScanStatus.SAFE, Layer.ALLOWLIST)
    r = scanner.scan("http://secure-login-7.verify-account3.xyz/update/pay?id=7")
    assert r.layer is Layer.MODEL and r.status in (ScanStatus.SUSPICIOUS, ScanStatus.MALICIOUS)
    r = scanner.scan("https://site3.com/about")
    assert (r.status, r.layer) == (ScanStatus.SAFE, Layer.MODEL)
    assert scanner.scan("https://bit.ly/x").status is ScanStatus.SUSPICIOUS
    assert scanner.scan("hello").status is ScanStatus.NON_URL_PAYLOAD
    assert scanner.scan("").status is ScanStatus.MALFORMED
    assert scanner.scan(None).status is ScanStatus.MALFORMED
    assert scanner.scan("a.com/" + "x" * MAX_PAYLOAD_CHARS).status is ScanStatus.MALFORMED
    assert r.elapsed_ms is not None


def test_scan_payments(scanner: Scanner) -> None:
    rows = make_set(5, 14, seed=1)
    for row in rows:
        r = scanner.scan(row["payload"])
        assert r.status is not ScanStatus.SAFE
        want = ScanStatus.PAYMENT_PARSED if row["kind"] == "valid" else ScanStatus.MALFORMED
        assert r.status is want, row
    assert scanner.scan("TWQRP://x").status is ScanStatus.PAYMENT_PARSED


def test_missing_model_is_unavailable(tmp_path: Path) -> None:
    r = Scanner(tmp_path, allowlist=Allowlist()).scan("https://site3.com/about")
    assert r.status is ScanStatus.UNAVAILABLE and r.error


def test_stale_model_is_unavailable(tmp_path: Path) -> None:
    d = _tiny_model(tmp_path)
    card = json.loads((d / CARD_FILE).read_text())
    card["feature_spec"] = "lexical-main-v0:old"
    (d / CARD_FILE).write_text(json.dumps(card))
    assert Scanner(d, allowlist=Allowlist()).scan("a.com/x").status is ScanStatus.UNAVAILABLE
    (d / MODEL_FILE).write_text((d / MODEL_FILE).read_text() + "\n")
    card["feature_spec"] = feature_spec_tag()
    (d / CARD_FILE).write_text(json.dumps(card))
    assert Scanner(d, allowlist=Allowlist()).scan("a.com/x").status is ScanStatus.UNAVAILABLE


def test_internal_error_is_unavailable(scanner: Scanner, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: object) -> None:
        raise RuntimeError("model exploded")

    model = scanner.load()
    monkeypatch.setattr(model, "verdict", boom)
    r = scanner.scan("https://site3.com/about")
    assert r.status is ScanStatus.UNAVAILABLE and "exploded" in (r.error or "")


def test_deadline_is_unavailable(scanner: Scanner) -> None:
    r = scanner.scan("https://site3.com/about", deadline_ms=-1)
    assert r.status is ScanStatus.UNAVAILABLE and "deadline" in r.reasons[0]


def test_unload_frees_model(scanner: Scanner) -> None:
    scanner.load()
    scanner.unload()
    assert scanner._model is None
    assert scanner.scan("https://site3.com/about").status is ScanStatus.SAFE
