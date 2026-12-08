"""Tests for the two-tier cascade (``quishguard.cascade``); no encoder download, no data."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from quishguard.cascade import (
    FUSED_COLUMNS,
    FUSED_WIDTH,
    MAX_INPUT_CHARS,
    Cascade,
    CascadeLayer,
    CascadeThresholds,
    EncoderError,
    EncoderInputError,
    check_input,
    fuse,
    fused_spec_tag,
)
from quishguard.cascade.fusion import EMB_COLUMNS, FusionError
from quishguard.features.lexical import MAIN_FEATURES, feature_spec_tag, main_features
from quishguard.features.normalize import normalize_url
from quishguard.result import ScanStatus

PATH_URL = "https://example.com/login?next=1"  # has_path True
BARE_URL = "https://www.example.org/"  # has_path False
ENC_NAME = "fake-encoder"
MSL = 64
T1_SPEC = feature_spec_tag()
T2_SPEC = fused_spec_tag(ENC_NAME, MSL)


class FakeEncoder:
    """Deterministic pseudo-embeddings: a seeded normal vector per text."""

    def __init__(self, fail_on: str | None = None, model_name: str = ENC_NAME) -> None:
        self.model_name = model_name
        self.max_seq_length = MSL
        self.dim = 384
        self.fail_on = fail_on
        self.calls = 0

    def encode_texts(self, texts: list[str]) -> npt.NDArray[np.float32]:
        self.calls += 1
        if self.fail_on is not None and self.fail_on in texts:
            raise RuntimeError("encoder exploded")
        rows = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little")
            rows.append(np.random.default_rng(seed).standard_normal(384))
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), 384)


class FakeBooster:
    """``predict`` returns a constant, or ``fn(frame)``."""

    def __init__(self, score: float | Callable[[pd.DataFrame], Any]) -> None:
        self.score = score
        self.calls = 0
        self.widths: list[int] = []

    def predict(self, data: pd.DataFrame) -> npt.NDArray[np.float64]:
        self.calls += 1
        self.widths.append(data.shape[1])
        if callable(self.score):
            return np.asarray(self.score(data), dtype=np.float64)
        return np.full(len(data), self.score, dtype=np.float64)


def thresholds(
    tau: tuple[float, float] = (0.5, 0.5),
    low: tuple[float, float] = (0.3, 0.3),
    high: tuple[float, float] = (0.8, 0.8),
) -> CascadeThresholds:
    """Tuples are (has_path=True, has_path=False)."""
    return CascadeThresholds(
        {True: tau[0], False: tau[1]},
        {True: low[0], False: low[1]},
        {True: high[0], False: high[1]},
    )


def cascade(
    s1: float | Callable[[pd.DataFrame], Any] = 0.9,
    s2: float | Callable[[pd.DataFrame], Any] = 0.5,
    th: CascadeThresholds | None = None,
    **kw: Any,
) -> Cascade:
    args: dict[str, Any] = {
        "tier1": FakeBooster(s1),
        "tier1_spec": T1_SPEC,
        "tier2": FakeBooster(s2),
        "tier2_spec": T2_SPEC,
        "encoder": FakeEncoder(),
        "thresholds": th or thresholds(),
    }
    return Cascade(**(args | kw))


def up(x: float) -> float:
    return float(np.nextafter(x, math.inf))


# ------------------------------------------------------------------ fusion


def test_fused_width_and_column_order() -> None:
    assert FUSED_WIDTH == 412 and len(FUSED_COLUMNS) == 412
    assert FUSED_COLUMNS[:28] == MAIN_FEATURES
    assert FUSED_COLUMNS[28:] == tuple(f"e{i}" for i in range(384)) == EMB_COLUMNS
    lex = pd.DataFrame([main_features(PATH_URL), main_features(BARE_URL)])
    emb = np.arange(2 * 384, dtype=np.float32).reshape(2, 384)
    x = fuse(lex, emb)
    assert x.shape == (2, 412)
    assert tuple(x.columns) == FUSED_COLUMNS
    assert all(dt == np.float64 for dt in x.dtypes)
    np.testing.assert_array_equal(x[list(MAIN_FEATURES)].to_numpy(), lex.to_numpy())
    np.testing.assert_array_equal(x[list(EMB_COLUMNS)].to_numpy(), emb.astype(np.float64))


def test_fuse_selects_lexical_columns_by_name() -> None:
    lex = pd.DataFrame([main_features(PATH_URL)])
    shuffled = lex[list(reversed(MAIN_FEATURES))].assign(extra=1.0)
    emb = np.zeros((1, 384))
    pd.testing.assert_frame_equal(fuse(shuffled, emb), fuse(lex, emb))
    np.testing.assert_array_equal(fuse(lex.to_numpy(), emb).to_numpy(), fuse(lex, emb).to_numpy())


@pytest.mark.parametrize(
    ("lex", "emb"),
    [
        (np.zeros((2, 28)), np.zeros((2, 383))),  # embedding too narrow
        (np.zeros((2, 27)), np.zeros((2, 384))),  # lexical too narrow
        (np.zeros((2, 28)), np.zeros((3, 384))),  # row counts differ
        (np.zeros(28), np.zeros((1, 384))),  # 1-D lexical
        (np.zeros((1, 28)), np.full((1, 384), np.nan)),  # non-finite embedding
        (pd.DataFrame({"url_len": [1.0]}), np.zeros((1, 384))),  # missing lexical columns
    ],
)
def test_fuse_rejects_bad_shapes(lex: Any, emb: Any) -> None:
    with pytest.raises(FusionError):
        fuse(lex, emb)


def test_fused_spec_tag_tracks_encoder_settings() -> None:
    tag = fused_spec_tag(ENC_NAME, 64)
    assert tag.startswith("fused-lexical-minilm-v1:") and tag == fused_spec_tag(ENC_NAME, 64)
    assert tag != fused_spec_tag(ENC_NAME, 128)
    assert tag != fused_spec_tag("other-encoder", 64)


# ------------------------------------------------------------------ input checks


def test_check_input_returns_normalised_text() -> None:
    assert check_input(PATH_URL) == normalize_url(PATH_URL) == "example.com/login?next=1"


@pytest.mark.parametrize(
    "bad",
    [None, 42, b"https://example.com", "", "   ", "https://", "x" * (MAX_INPUT_CHARS + 1)],
)
def test_check_input_rejects(bad: object) -> None:
    with pytest.raises(EncoderInputError) as e:
        check_input(bad)
    assert isinstance(e.value, EncoderError) and isinstance(e.value, ValueError)


def test_check_input_length_boundary() -> None:
    base = "https://example.com/"
    at_cap = base + "a" * (MAX_INPUT_CHARS - len(base))
    assert len(at_cap) == MAX_INPUT_CHARS
    assert check_input(at_cap)
    with pytest.raises(EncoderInputError):
        check_input(at_cap + "a")


# ------------------------------------------------------------------ decision boundaries


def test_tier1_boundary_le_is_safe_gt_escalates() -> None:
    tau = 0.42
    c = cascade(s1=tau, th=thresholds(tau=(tau, tau)))
    r = c.classify(PATH_URL)
    assert (r.status, r.layer, r.s1, r.s2) == (ScanStatus.SAFE, CascadeLayer.TIER1, tau, None)
    assert c.encoder is not None and c.encoder.calls == 0  # type: ignore[attr-defined]
    r = cascade(s1=up(tau), th=thresholds(tau=(tau, tau))).classify(PATH_URL)
    assert r.layer is CascadeLayer.TIER2 and r.escalated and r.s2 is not None


@pytest.mark.parametrize(
    ("s2", "status"),
    [
        (0.0, ScanStatus.SAFE),
        (0.3, ScanStatus.SAFE),  # == theta_low
        (up(0.3), ScanStatus.SUSPICIOUS),
        (0.8, ScanStatus.SUSPICIOUS),  # == theta_high
        (up(0.8), ScanStatus.MALICIOUS),
        (1.0, ScanStatus.MALICIOUS),
    ],
)
def test_tier2_boundaries(s2: float, status: ScanStatus) -> None:
    r = cascade(s1=0.9, s2=s2).classify(PATH_URL)
    assert (r.status, r.layer, r.s2) == (status, CascadeLayer.TIER2, s2)


def test_thresholds_are_per_stratum() -> None:
    th = thresholds(tau=(0.9, 0.1), low=(0.2, 0.6), high=(0.7, 0.95))
    c = cascade(s1=0.5, s2=0.65, th=th)
    path, bare = c.classify_batch([PATH_URL, BARE_URL])
    assert path.has_path is True and bare.has_path is False
    assert (path.status, path.layer) == (ScanStatus.SAFE, CascadeLayer.TIER1)  # 0.5 <= 0.9
    assert (bare.status, bare.layer) == (ScanStatus.SUSPICIOUS, CascadeLayer.TIER2)  # 0.6 < 0.65
    c = cascade(s1=0.95, s2=0.65, th=th)
    path, bare = c.classify_batch([PATH_URL, BARE_URL])
    assert path.status is ScanStatus.SUSPICIOUS  # 0.2 < 0.65 <= 0.7
    assert bare.status is ScanStatus.SUSPICIOUS
    c = cascade(s1=0.95, s2=0.8, th=th)
    assert [r.status for r in c.classify_batch([PATH_URL, BARE_URL])] == [
        ScanStatus.MALICIOUS,  # 0.8 > 0.7
        ScanStatus.SUSPICIOUS,  # 0.8 <= 0.95
    ]


def test_minus_inf_tau_escalates_everything() -> None:
    r = cascade(s1=0.0, s2=0.0, th=thresholds(tau=(-math.inf, -math.inf))).classify(PATH_URL)
    assert (r.status, r.layer) == (ScanStatus.SAFE, CascadeLayer.TIER2)


def test_tier2_receives_412_columns_in_order() -> None:
    seen: list[tuple[str, ...]] = []

    def s2(x: pd.DataFrame) -> npt.NDArray[np.float64]:
        seen.append(tuple(x.columns))
        return np.full(len(x), 0.5)

    cascade(s2=s2).classify_batch([PATH_URL, BARE_URL])
    assert seen == [FUSED_COLUMNS]


# ------------------------------------------------------------------ failures are never SAFE


def _raise(_: pd.DataFrame) -> Any:
    raise RuntimeError("boom")


CONFIG_FAILURES: dict[str, dict[str, Any]] = {
    "tier 1 missing": {"tier1": None},
    "tier 1 spec mismatch": {"tier1_spec": "lexical-main-v0:000000000000"},
    "tier 1 spec missing": {"tier1_spec": None},
    "tier 2 missing": {"tier2": None},
    "tier 2 spec mismatch": {"tier2_spec": fused_spec_tag(ENC_NAME, 128)},
    "encoder missing": {"encoder": None},
    "encoder differs from tier 2 spec": {"encoder": FakeEncoder(model_name="other")},
    "thresholds missing": {"thresholds": None},
    "tau NaN": {"th": thresholds(tau=(math.nan, 0.5))},
    "theta_high +inf": {"th": thresholds(high=(math.inf, 0.8))},
    "theta inverted": {"th": thresholds(low=(0.9, 0.3), high=(0.8, 0.8))},
    "stratum missing": {
        "th": CascadeThresholds({True: 0.5}, {True: 0.3, False: 0.3}, {True: 0.8, False: 0.8})
    },
}


@pytest.mark.parametrize("name", list(CONFIG_FAILURES))
@pytest.mark.parametrize("s1", [0.0, 0.99])  # would be cleared / escalated if configured
def test_config_problems_are_unavailable(name: str, s1: float) -> None:
    c = cascade(s1=s1, s2=0.0, **CONFIG_FAILURES[name])
    assert c.config_problem()
    for r in c.classify_batch([PATH_URL, BARE_URL]):
        assert r.status is ScanStatus.UNAVAILABLE and r.layer is CascadeLayer.ERROR and r.error


@pytest.mark.parametrize("s1", [_raise, math.nan, math.inf, lambda x: np.zeros(len(x) + 1)])
def test_tier1_failures_are_unavailable(s1: Any) -> None:
    for r in cascade(s1=s1).classify_batch([PATH_URL, BARE_URL]):
        assert r.status is ScanStatus.UNAVAILABLE and r.layer is CascadeLayer.ERROR


@pytest.mark.parametrize(
    "kw",
    [
        {"s2": _raise},
        {"s2": math.nan},
        {"s2": -math.inf},
        {"s2": lambda x: np.zeros((len(x), 2))},
        {"encoder": FakeEncoder(fail_on=normalize_url(PATH_URL))},
    ],
)
def test_tier2_failures_after_escalation_are_suspicious(kw: dict[str, Any]) -> None:
    r = cascade(s1=0.99, **kw).classify(PATH_URL)
    assert (r.status, r.layer, r.s1) == (ScanStatus.SUSPICIOUS, CascadeLayer.ERROR, 0.99)
    assert r.error


def test_one_failing_row_does_not_change_others() -> None:
    enc = FakeEncoder(fail_on=normalize_url(PATH_URL))
    c = cascade(s1=0.99, s2=0.1, encoder=enc)
    path, bare = c.classify_batch([PATH_URL, BARE_URL])
    assert path.status is ScanStatus.SUSPICIOUS and path.layer is CascadeLayer.ERROR
    assert (bare.status, bare.layer) == (ScanStatus.SAFE, CascadeLayer.TIER2)
    assert [c.classify(u) for u in (PATH_URL, BARE_URL)] == [path, bare]


def test_feature_extraction_failure_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import quishguard.cascade.cascade as mod

    def boom(_: str) -> dict[str, float]:
        raise RuntimeError("tldextract broke")

    monkeypatch.setattr(mod, "main_features", boom)
    r = cascade(s1=0.0).classify(PATH_URL)
    assert r.status is ScanStatus.UNAVAILABLE


@pytest.mark.parametrize(
    "bad",
    [None, 7, "", "  \t", "https://", "https://example.com/" + "a" * MAX_INPUT_CHARS],
)
def test_malformed_and_overlong_input(bad: object) -> None:
    c = cascade(s1=0.0, s2=0.0)
    r = c.classify(bad)
    assert (r.status, r.layer) == (ScanStatus.MALFORMED, CascadeLayer.INPUT) and r.error
    assert c.tier1.calls == 0  # type: ignore[union-attr]


def test_url_at_qr_capacity_is_scored() -> None:
    base = "https://example.com/"
    url = base + "a" * (MAX_INPUT_CHARS - len(base))
    r = cascade(s1=0.99, s2=0.99).classify(url)
    assert (r.status, r.layer) == (ScanStatus.MALICIOUS, CascadeLayer.TIER2)


def test_mixed_batch_matches_single_calls_and_never_safe_on_error() -> None:
    urls: list[object] = [PATH_URL, BARE_URL, "", None, "https://a.example.net/x/y", "x" * 8000]

    def s1(x: pd.DataFrame) -> npt.NDArray[np.float64]:
        return np.where(x["has_path"].to_numpy() > 0, 0.9, 0.1)

    c = cascade(s1=s1, s2=lambda x: np.linspace(0.2, 0.9, len(x)) if len(x) > 1 else [0.5])
    c1 = cascade(s1=s1, s2=0.5)
    batch = c1.classify_batch(urls)
    assert batch == [c1.classify(u) for u in urls]
    assert [r.status for r in batch] == [
        ScanStatus.SUSPICIOUS,
        ScanStatus.SAFE,
        ScanStatus.MALFORMED,
        ScanStatus.MALFORMED,
        ScanStatus.SUSPICIOUS,
        ScanStatus.MALFORMED,
    ]
    assert len(c.classify_batch(urls)) == len(urls)


def test_classify_never_raises_on_unexpected_errors() -> None:
    c = cascade()
    c.thresholds = "not thresholds"  # type: ignore[assignment]
    r = c.classify(PATH_URL)
    assert r.status is ScanStatus.UNAVAILABLE


# ------------------------------------------------------------------ thresholds I/O


def test_thresholds_round_trip_json_keys() -> None:
    th = thresholds(tau=(0.1, -math.inf), low=(0.2, 0.3), high=(0.4, 0.5))
    d = th.to_dict()
    assert d["tau"] == {"true": 0.1, "false": -math.inf}
    back = CascadeThresholds.from_dict(d)
    assert back == th and back.problem() is None


# ------------------------------------------------------------------ determinism


def _tiny_booster(seed: int) -> lgb.Booster:
    rng = np.random.default_rng(0)
    urls = [f"https://site{i}.example.com/p{i % 7}" for i in range(300)]
    lex = pd.DataFrame([main_features(u) for u in urls])
    emb = FakeEncoder().encode_texts([normalize_url(u) for u in urls])
    x = fuse(lex, emb)
    y = (emb[:, 0] + 0.3 * rng.standard_normal(len(urls)) > 0).astype(int)
    params = {
        "objective": "binary",
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_child_samples": 5,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "n_jobs": 1,
        "verbose": -1,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
    }
    return lgb.train(params, lgb.Dataset(x, y), num_boost_round=20)


def test_determinism_with_fixed_seed() -> None:
    a, b = _tiny_booster(1), _tiny_booster(1)
    assert a.feature_name() == list(FUSED_COLUMNS)
    urls = [PATH_URL, BARE_URL, "https://login.example-bank.co/verify?id=9"]
    th = thresholds(tau=(0.0, 0.0), low=(0.4, 0.4), high=(0.6, 0.6))

    def run(booster: lgb.Booster) -> list[Any]:
        c = cascade(s1=0.5, th=th, tier2=booster)
        return c.classify_batch(urls)

    first, second = run(a), run(b)
    assert first == second == run(a)
    assert all(r.layer is CascadeLayer.TIER2 and r.s2 is not None for r in first)
    enc = FakeEncoder()
    np.testing.assert_array_equal(enc.encode_texts(["a.b/c"]), enc.encode_texts(["a.b/c"]))
