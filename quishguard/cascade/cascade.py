"""Two-tier cascade decision logic.

Per URL, with thresholds chosen per ``has_path`` stratum:

- **Tier 1** (lexical L0 score ``s1``): ``s1 <= tau`` -> ``SAFE`` (layer ``tier1``);
  ``s1 > tau`` -> escalate.
- **Tier 2** (fused score ``s2``): ``s2 <= theta_low`` -> ``SAFE``;
  ``theta_low < s2 <= theta_high`` -> ``SUSPICIOUS``; ``s2 > theta_high`` -> ``MALICIOUS``.

Failure handling (never ``SAFE``):

- input that is not a string, empty, normalises to nothing or is longer than the
  QR capacity (7,089 characters) -> ``MALFORMED`` (layer ``input``);
- a configuration problem (missing Tier-1 or Tier-2 booster, missing encoder,
  feature-spec tag mismatch, missing / NaN / inverted thresholds) ->
  ``UNAVAILABLE`` for every URL, including ones Tier 1 would clear: a
  misconfigured cascade does not serve verdicts;
- an exception or non-finite score in Tier 1 -> ``UNAVAILABLE``;
- an exception or non-finite score in Tier 2 after escalation -> ``SUSPICIOUS``
  (Tier 1 already found the URL above ``tau``).

``classify_batch`` and ``classify`` give identical results: a batch-level failure
is retried row by row so one bad row cannot change another row's verdict.
Neither method raises. ``quishguard.scan`` does not use this module.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from quishguard.cascade.encoder import EncoderInputError, TextEncoder, check_input
from quishguard.cascade.fusion import fuse, fused_spec_tag
from quishguard.features.lexical import MAIN_FEATURES, feature_spec_tag, main_features
from quishguard.result import ScanStatus

STRATA = (True, False)


class Booster(Protocol):
    def predict(self, data: Any) -> Any: ...


class CascadeLayer(StrEnum):
    INPUT = "input"
    TIER1 = "tier1"
    TIER2 = "tier2"
    ERROR = "error"


@dataclass(frozen=True)
class CascadeResult:
    status: ScanStatus
    layer: CascadeLayer
    s1: float | None = None
    s2: float | None = None
    has_path: bool | None = None
    reason: str = ""
    error: str | None = None

    @property
    def escalated(self) -> bool:
        return self.layer is CascadeLayer.TIER2


def _stratum_key(key: object) -> bool:
    if isinstance(key, bool):
        return key
    if key in ("true", "True"):
        return True
    if key in ("false", "False"):
        return False
    raise ValueError(f"unknown stratum key {key!r}")


@dataclass(frozen=True)
class CascadeThresholds:
    """Per-stratum ``tau`` (Tier 1) and ``theta_low`` / ``theta_high`` (Tier 2)."""

    tau: Mapping[bool, float]
    theta_low: Mapping[bool, float]
    theta_high: Mapping[bool, float]

    @classmethod
    def from_dict(cls, d: Mapping[str, Mapping[Any, Any]]) -> CascadeThresholds:
        """From ``{"tau": {"true": x, "false": y}, "theta_low": {...}, "theta_high": {...}}``."""
        parts = {
            name: {_stratum_key(k): float(v) for k, v in d[name].items()}
            for name in ("tau", "theta_low", "theta_high")
        }
        return cls(parts["tau"], parts["theta_low"], parts["theta_high"])

    def to_dict(self) -> dict[str, dict[str, float]]:
        def js(m: Mapping[bool, float]) -> dict[str, float]:
            return {"true" if k else "false": float(v) for k, v in m.items()}

        return {
            "tau": js(self.tau),
            "theta_low": js(self.theta_low),
            "theta_high": js(self.theta_high),
        }

    def problem(self) -> str | None:
        """Why these thresholds cannot be used, or ``None``. ``-inf`` is allowed."""
        for name, m in (
            ("tau", self.tau),
            ("theta_low", self.theta_low),
            ("theta_high", self.theta_high),
        ):
            for s in STRATA:
                if s not in m:
                    return f"{name} has no threshold for has_path={s}"
                v = m[s]
                if not isinstance(v, float | int) or math.isnan(v) or v == math.inf:
                    return f"{name}[has_path={s}] is {v!r}"
        for s in STRATA:
            if self.theta_low[s] > self.theta_high[s]:
                return f"theta_low > theta_high for has_path={s}"
        return None


def tier1_escalates(s1: float, has_path: bool, th: CascadeThresholds) -> bool:
    """``s1 > tau`` of the row's stratum (``s1 <= tau`` is cleared as SAFE)."""
    return s1 > th.tau[has_path]


def tier2_status(s2: float, has_path: bool, th: CascadeThresholds) -> ScanStatus:
    if s2 > th.theta_high[has_path]:
        return ScanStatus.MALICIOUS
    if s2 > th.theta_low[has_path]:
        return ScanStatus.SUSPICIOUS
    return ScanStatus.SAFE


_T2_REASON = {
    ScanStatus.SAFE: "tier 2 score at or below theta_low",
    ScanStatus.SUSPICIOUS: "tier 2 score above theta_low",
    ScanStatus.MALICIOUS: "tier 2 score above theta_high",
}


class Cascade:
    """Tier-1 booster + encoder + Tier-2 booster + thresholds, with their spec tags.

    ``tier1_spec`` / ``tier2_spec`` are the tags recorded with the boosters when
    they were trained; they must equal ``feature_spec_tag()`` and
    ``fused_spec_tag(encoder.model_name, encoder.max_seq_length)``.
    """

    def __init__(
        self,
        tier1: Booster | None,
        tier1_spec: str | None,
        tier2: Booster | None,
        tier2_spec: str | None,
        encoder: TextEncoder | None,
        thresholds: CascadeThresholds | None,
    ) -> None:
        self.tier1 = tier1
        self.tier1_spec = tier1_spec
        self.tier2 = tier2
        self.tier2_spec = tier2_spec
        self.encoder = encoder
        self.thresholds = thresholds

    # ------------------------------------------------------------ config

    def config_problem(self) -> str | None:
        """Why this cascade cannot serve any verdict, or ``None``."""
        try:
            if self.tier1 is None:
                return "tier 1 model missing"
            if self.tier1_spec != feature_spec_tag():
                return f"tier 1 feature spec {self.tier1_spec!r} != {feature_spec_tag()!r}"
            if self.thresholds is None:
                return "thresholds missing"
            th_problem = self.thresholds.problem()
            if th_problem:
                return th_problem
            if self.tier2 is None:
                return "tier 2 model missing"
            if self.encoder is None:
                return "encoder missing"
            expected = fused_spec_tag(self.encoder.model_name, self.encoder.max_seq_length)
            if self.tier2_spec != expected:
                return f"tier 2 feature spec {self.tier2_spec!r} != {expected!r}"
        except Exception as e:
            return f"configuration check failed: {type(e).__name__}: {e}"
        return None

    # ------------------------------------------------------------ scoring

    def _tier1_scores(self, feats: list[dict[str, float]]) -> npt.NDArray[np.float64]:
        assert self.tier1 is not None
        x = pd.DataFrame(feats, columns=list(MAIN_FEATURES)).astype(np.float64)
        s = np.asarray(self.tier1.predict(x), dtype=np.float64).reshape(-1)
        if s.shape != (len(feats),):
            raise ValueError(f"tier 1 returned {s.shape} scores for {len(feats)} rows")
        return s

    def _tier2_scores(
        self, feats: list[dict[str, float]], texts: list[str]
    ) -> npt.NDArray[np.float64]:
        assert self.tier2 is not None and self.encoder is not None
        emb = self.encoder.encode_texts(texts)
        x = fuse(pd.DataFrame(feats, columns=list(MAIN_FEATURES)), emb)
        s = np.asarray(self.tier2.predict(x), dtype=np.float64).reshape(-1)
        if s.shape != (len(texts),):
            raise ValueError(f"tier 2 returned {s.shape} scores for {len(texts)} rows")
        return s

    @staticmethod
    def _with_retry(fn: Any, *cols: list[Any]) -> list[tuple[float | None, str | None]]:
        """Score a batch; on failure score each row alone. ``(score, error)`` per row."""
        n = len(cols[0])
        try:
            return [(float(v), None) for v in fn(*cols)]
        except Exception as e:
            if n == 1:
                return [(None, f"{type(e).__name__}: {e}")]
        return [r for i in range(n) for r in Cascade._with_retry(fn, *([c[i]] for c in cols))]

    # ------------------------------------------------------------ public

    def classify(self, url: object) -> CascadeResult:
        """One URL. Never raises."""
        return self.classify_batch([url])[0]

    def classify_batch(self, urls: Sequence[object]) -> list[CascadeResult]:
        """Many URLs (same verdicts as ``classify`` on each). Never raises."""
        n = len(urls)
        out: list[CascadeResult | None] = [None] * n
        try:
            problem = self.config_problem()
            if problem:
                return [
                    CascadeResult(
                        ScanStatus.UNAVAILABLE,
                        CascadeLayer.ERROR,
                        reason="cascade unavailable",
                        error=problem,
                    )
                    for _ in range(n)
                ]
            th = self.thresholds
            assert th is not None
            idx: list[int] = []
            texts: list[str] = []
            feats: list[dict[str, float]] = []
            for i, u in enumerate(urls):
                try:
                    text = check_input(u)
                except EncoderInputError as e:
                    out[i] = CascadeResult(
                        ScanStatus.MALFORMED,
                        CascadeLayer.INPUT,
                        reason="invalid input",
                        error=str(e),
                    )
                    continue
                try:
                    assert isinstance(u, str)
                    feats.append(main_features(u))
                except Exception as e:
                    out[i] = CascadeResult(
                        ScanStatus.UNAVAILABLE,
                        CascadeLayer.ERROR,
                        reason="feature extraction failed",
                        error=f"{type(e).__name__}: {e}",
                    )
                    continue
                idx.append(i)
                texts.append(text)
            if idx:
                s1s = self._with_retry(self._tier1_scores, feats)
                esc: list[int] = []  # positions in idx
                for j, (s1, err) in enumerate(s1s):
                    i, hp = idx[j], bool(feats[j]["has_path"])
                    if s1 is None or not math.isfinite(s1):
                        out[i] = CascadeResult(
                            ScanStatus.UNAVAILABLE,
                            CascadeLayer.ERROR,
                            s1=s1,
                            has_path=hp,
                            reason="tier 1 failed",
                            error=err or f"non-finite tier 1 score {s1}",
                        )
                    elif not tier1_escalates(s1, hp, th):
                        out[i] = CascadeResult(
                            ScanStatus.SAFE,
                            CascadeLayer.TIER1,
                            s1=s1,
                            has_path=hp,
                            reason="tier 1 score at or below tau",
                        )
                    else:
                        esc.append(j)
                if esc:
                    s2s = self._with_retry(
                        self._tier2_scores,
                        [feats[j] for j in esc],
                        [texts[j] for j in esc],
                    )
                    for j, (s2, err) in zip(esc, s2s, strict=True):
                        i, hp, s1 = idx[j], bool(feats[j]["has_path"]), s1s[j][0]
                        if s2 is None or not math.isfinite(s2):
                            out[i] = CascadeResult(
                                ScanStatus.SUSPICIOUS,
                                CascadeLayer.ERROR,
                                s1=s1,
                                s2=s2,
                                has_path=hp,
                                reason="escalated; tier 2 failed",
                                error=err or f"non-finite tier 2 score {s2}",
                            )
                        else:
                            st = tier2_status(s2, hp, th)
                            out[i] = CascadeResult(
                                st,
                                CascadeLayer.TIER2,
                                s1=s1,
                                s2=s2,
                                has_path=hp,
                                reason=_T2_REASON[st],
                            )
        except Exception as e:  # defensive: anything unexpected is UNAVAILABLE, never SAFE
            err = f"{type(e).__name__}: {e}"
            return [
                r
                if r is not None
                else CascadeResult(
                    ScanStatus.UNAVAILABLE,
                    CascadeLayer.ERROR,
                    reason="cascade error",
                    error=err,
                )
                for r in out
            ]
        return [
            r
            if r is not None
            else CascadeResult(
                ScanStatus.UNAVAILABLE, CascadeLayer.ERROR, reason="no verdict produced"
            )
            for r in out
        ]
