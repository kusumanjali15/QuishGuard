"""Shared paths and helpers for the data / training / evaluation scripts.

Run every script from the repository root, e.g. ``python scripts/train_l0.py``.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
RAW = DATA / "raw"
MANUAL = DATA / "manual"
OPEN = DATA / "open"
RESULTS = DATA / "results"
DATASET = OPEN / "urls_labeled.csv"
MODELS = ROOT / "quishguard" / "models"
DOCS = ROOT / "docs"

TW_SCAM = MANUAL / "tw_scam.csv"  # url[, source]          phishing only (raw import)
TW_TEST = OPEN / "tw_test.csv"  # Taiwan test set built by build_dataset.py (scam + legit_tw)
TW_LOGIN = MANUAL / "tw_login_verified.csv"  # url[, institution_type]  legitimate only
HOLDOUT_SOURCE = "mendeley"
LOSO_SOURCE = "commoncrawl"
USER_AGENT = "QuishGuard-research/1.0 (+https://github.com/kusumanjali15/QuishGuard)"


def make_logger(name: str) -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


def elapsed(t0: float) -> str:
    s = time.time() - t0
    return f"{s / 60:.1f} min" if s >= 90 else f"{s:.1f} s"


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default), encoding="utf-8")
    tmp.replace(path)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_dataset() -> pd.DataFrame:
    if not DATASET.exists():
        raise SystemExit(f"{DATASET} not found: run scripts/build_dataset.py first")
    df = pd.read_csv(DATASET, dtype={"url": str, "registered_domain": str, "source": str})
    df["has_path"] = df["has_path"].astype(bool)
    df["hosting_platform"] = df["hosting_platform"].astype(bool)
    return df


def with_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the 28 main features (cached per dataset file in data/open/)."""
    from quishguard.features.lexical import MAIN_FEATURES, feature_spec_tag, features_frame

    cache = OPEN / f"features_{feature_spec_tag().replace(':', '_')}.parquet"
    if cache.exists() and DATASET.exists() and cache.stat().st_mtime > DATASET.stat().st_mtime:
        f = pd.read_parquet(cache)
        if len(f) == len(df) and (f["url"].to_numpy() == df["url"].to_numpy()).all():
            return _join(df, f[list(MAIN_FEATURES)])
    f = features_frame(df["url"])
    if len(df) > 1000:
        f.assign(url=df["url"].to_numpy()).to_parquet(cache, index=False)
    return _join(df, f)


def _join(df: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Rows + feature columns; ``has_path`` stays the boolean key column."""
    base = df.reset_index(drop=True)
    f = f.reset_index(drop=True).drop(columns=[c for c in f.columns if c in base.columns])
    return pd.concat([base, f], axis=1)


def load_tw_test() -> pd.DataFrame:
    """The Taiwan test set (``label`` and ``part`` per row) with features."""
    from quishguard.features.lexical import features_frame

    if not TW_TEST.exists():
        return pd.DataFrame()
    df = pd.read_csv(TW_TEST, dtype={"url": str, "registered_domain": str, "site_type": str})
    df["label"] = df["label"].astype(int)
    f = features_frame(df["url"])
    df["has_path"] = f["has_path"].astype(bool).to_numpy()
    return _join(df, f)


def load_url_set(path: Path, label: int) -> pd.DataFrame:
    """A Taiwan test set (one URL column, optional extra columns) with keys and features."""
    from quishguard.features.lexical import registered_domain

    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype=str).dropna(subset=["url"])
    df = df[df["url"].str.strip() != ""].reset_index(drop=True)
    df["label"] = label
    df["registered_domain"] = df["url"].map(registered_domain)
    from quishguard.features.lexical import features_frame

    f = features_frame(df["url"])
    df["has_path"] = f["has_path"].astype(bool).to_numpy()
    return _join(df, f)
