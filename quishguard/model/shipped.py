"""The shipped Tier-1 model: booster + model card (feature tag, thresholds, calibration).

Files in ``quishguard/models/``:

- ``l0_model.txt``: LightGBM booster (text format), written by ``scripts/train_l0.py``;
- ``model_card.json``: feature-spec tag, per-stratum thresholds, calibration knots,
  SHA-256 of the booster, training summary.

Decision per stratum (``has_path`` true / false) on the raw booster score ``s``:
``s > malicious`` -> MALICIOUS (0.1% FPR threshold), ``s > suspicious`` ->
SUSPICIOUS (1% FPR threshold), otherwise SAFE. Loading refuses a booster whose hash
or feature tag differs from the card, so a stale model is never served.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quishguard.features.lexical import MAIN_FEATURES, feature_spec_tag, main_features
from quishguard.result import ScanStatus

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_FILE = "l0_model.txt"
CARD_FILE = "model_card.json"


class ModelUnavailable(RuntimeError):
    """The shipped model is missing, stale or corrupt."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class Verdict:
    status: ScanStatus
    score: float
    risk: float
    has_path: bool
    threshold_suspicious: float
    threshold_malicious: float


class ShippedModel:
    def __init__(self, booster: Any, card: dict[str, Any]) -> None:
        self.booster = booster
        self.card = card
        th = card["thresholds"]
        self.suspicious = {
            True: float(th["path"]["suspicious"]),
            False: float(th["bare"]["suspicious"]),
        }
        self.malicious = {
            True: float(th["path"]["malicious"]),
            False: float(th["bare"]["malicious"]),
        }
        cal = card.get("calibration") or {}
        self._cx = np.asarray(cal.get("x", [0.0, 1.0]), dtype=np.float64)
        self._cy = np.asarray(cal.get("y", [0.0, 1.0]), dtype=np.float64)

    @classmethod
    def load(cls, model_dir: str | Path = MODEL_DIR) -> ShippedModel:
        d = Path(model_dir)
        mf, cf = d / MODEL_FILE, d / CARD_FILE
        if not mf.exists() or not cf.exists():
            raise ModelUnavailable(f"no trained model in {d} (run scripts/train_l0.py, see README)")
        card = json.loads(cf.read_text(encoding="utf-8"))
        if card.get("feature_spec") != feature_spec_tag():
            raise ModelUnavailable(
                f"model feature spec {card.get('feature_spec')!r} != code {feature_spec_tag()!r}"
            )
        if card.get("model_sha256") and card["model_sha256"] != sha256_file(mf):
            raise ModelUnavailable("model file hash does not match model_card.json")
        import lightgbm as lgb

        return cls(lgb.Booster(model_file=str(mf)), card)

    def score(self, url: str) -> tuple[float, bool]:
        f = main_features(url)
        x = pd.DataFrame([f], columns=list(MAIN_FEATURES)).astype(np.float64)
        s = float(np.asarray(self.booster.predict(x)).reshape(-1)[0])
        if not np.isfinite(s):
            raise ValueError(f"non-finite model score {s}")
        return s, bool(f["has_path"])

    def risk(self, score: float) -> float:
        return float(np.interp(score, self._cx, self._cy))

    def verdict(self, url: str) -> Verdict:
        s, hp = self.score(url)
        if s > self.malicious[hp]:
            st = ScanStatus.MALICIOUS
        elif s > self.suspicious[hp]:
            st = ScanStatus.SUSPICIOUS
        else:
            st = ScanStatus.SAFE
        return Verdict(st, s, self.risk(s), hp, self.suspicious[hp], self.malicious[hp])
