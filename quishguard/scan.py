"""``scan()``: the SDK entry point. Layers run cheapest first; the first that can decide, decides.

    payload -> Tier 0 router -> payment branch (EMVCo / TWQRP)
                             -> shortened link (no expansion)  -> SUSPICIOUS
                             -> allowlist                      -> SAFE (confirmed institution)
                             -> Tier 1 lexical model           -> SAFE / SUSPICIOUS / MALICIOUS

Host non-intrusion requirements (R1-R5):

- R1 interface isolation: ``scan`` never raises; every exception becomes ``UNAVAILABLE``.
- R2 idle silence: no threads, timers or background work; nothing runs between scans.
- R3 bounded, reclaimable memory: the model loads on first use; ``Scanner.unload`` frees it.
- R4 bounded response: a scan that exceeds ``deadline_ms`` returns ``UNAVAILABLE``
  instead of a late verdict (checked after every layer). A one-off cold model load
  is not charged; call ``Scanner.load()`` at app start to keep it off the scan path.
- R5 no network on the scan path: offline public-suffix snapshot, local model, no
  link expansion, no lookups.

A failure, timeout or missing model never returns ``SAFE``.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from quishguard.allowlist import Allowlist
from quishguard.model.shipped import MODEL_DIR, ModelUnavailable, ShippedModel
from quishguard.result import Layer, ScanResult, ScanStatus
from quishguard.router import PayloadType, route
from quishguard.twqr.payment_checks import check_payment

MAX_PAYLOAD_CHARS = 7089  # maximum QR capacity (ISO/IEC 18004, version 40, numeric mode)
DEFAULT_DEADLINE_MS = 250.0


class _Deadline(Exception):
    pass


class Scanner:
    def __init__(
        self,
        model_dir: str | Path = MODEL_DIR,
        allowlist: Allowlist | None = None,
        deadline_ms: float = DEFAULT_DEADLINE_MS,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.allowlist = allowlist if allowlist is not None else Allowlist.from_csv()
        self.deadline_ms = deadline_ms
        self._model: ShippedModel | None = None
        self._lock = threading.Lock()

    # R3
    def load(self) -> ShippedModel:
        with self._lock:
            if self._model is None:
                self._model = ShippedModel.load(self.model_dir)
            return self._model

    def unload(self) -> None:
        with self._lock:
            self._model = None

    def scan(self, payload: object, deadline_ms: float | None = None) -> ScanResult:
        t0 = time.perf_counter()
        budget = self.deadline_ms if deadline_ms is None else deadline_ms
        load_ms = [0.0]  # a cold model load is not charged to the deadline

        def check() -> None:
            if (time.perf_counter() - t0) * 1000 - load_ms[0] > budget:
                raise _Deadline

        def load() -> ShippedModel:
            if self._model is not None:
                return self._model
            t = time.perf_counter()
            m = self.load()
            load_ms[0] += (time.perf_counter() - t) * 1000
            return m

        def done(r: ScanResult) -> ScanResult:
            return ScanResult(
                r.status,
                r.layer,
                r.payload_type,
                r.score,
                r.reasons,
                r.payment,
                r.error,
                round((time.perf_counter() - t0) * 1000, 3),
                r.details,
            )

        try:
            return done(self._scan(payload, check, load))
        except _Deadline:
            return done(
                ScanResult(
                    ScanStatus.UNAVAILABLE,
                    Layer.ERROR,
                    reasons=(f"deadline of {budget:g} ms exceeded",),
                )
            )
        except ModelUnavailable as e:
            return done(
                ScanResult(
                    ScanStatus.UNAVAILABLE,
                    Layer.MODEL,
                    reasons=("model unavailable",),
                    error=str(e),
                )
            )
        except Exception as e:  # R1: never raise, never SAFE
            return done(
                ScanResult(
                    ScanStatus.UNAVAILABLE,
                    Layer.ERROR,
                    reasons=("internal error",),
                    error=f"{type(e).__name__}: {e}",
                )
            )

    def _scan(
        self, payload: object, check: Callable[[], None], load: Callable[[], ShippedModel]
    ) -> ScanResult:
        if not isinstance(payload, str):
            return ScanResult(
                ScanStatus.MALFORMED,
                Layer.INPUT,
                reasons=(f"payload must be text, got {type(payload).__name__}",),
            )
        if len(payload) > MAX_PAYLOAD_CHARS:
            return ScanResult(
                ScanStatus.MALFORMED,
                Layer.INPUT,
                reasons=(f"payload longer than {MAX_PAYLOAD_CHARS} characters",),
            )
        kind = route(payload)
        check()
        pt = kind.value
        if kind is PayloadType.EMPTY:
            return ScanResult(ScanStatus.MALFORMED, Layer.ROUTER, pt, reasons=("empty payload",))
        if kind is PayloadType.NON_URL:
            return ScanResult(
                ScanStatus.NON_URL_PAYLOAD,
                Layer.ROUTER,
                pt,
                reasons=("not a web link or payment code; not analysed",),
            )
        if kind is PayloadType.TWQRP_PAYMENT:
            return ScanResult(
                ScanStatus.PAYMENT_PARSED,
                Layer.PAYMENT,
                pt,
                reasons=(
                    "TWQRP payment format recognised; not analysed in depth",
                    "payee authenticity is not verified",
                ),
            )
        if kind is PayloadType.EMVCO_PAYMENT:
            rep = check_payment(payload.strip())
            if not rep.valid:
                return ScanResult(
                    ScanStatus.MALFORMED,
                    Layer.PAYMENT,
                    pt,
                    reasons=rep.defects,
                    payment=rep.to_dict(),
                )
            return ScanResult(
                ScanStatus.PAYMENT_PARSED,
                Layer.PAYMENT,
                pt,
                reasons=(
                    "structurally valid EMVCo payment code",
                    "payee authenticity is not verified",
                ),
                payment=rep.to_dict(),
            )
        url = payload.strip()
        if kind is PayloadType.SHORTENED_URL:
            return ScanResult(
                ScanStatus.SUSPICIOUS,
                Layer.ROUTER,
                pt,
                reasons=("shortened link hides its destination; not expanded offline",),
            )
        hit = self.allowlist.match(url)
        check()
        if hit is not None:
            return ScanResult(
                ScanStatus.SAFE,
                Layer.ALLOWLIST,
                pt,
                reasons=(f"confirmed {hit.category} domain {hit.domain} ({hit.match_type})",),
                details={"allowlist_domain": hit.domain},
            )
        model = load()
        check()
        v = model.verdict(url)
        check()
        reason = {
            ScanStatus.SAFE: "model score at or below the 1% FPR threshold",
            ScanStatus.SUSPICIOUS: "model score above the 1% FPR threshold",
            ScanStatus.MALICIOUS: "model score above the 0.1% FPR threshold",
        }[v.status]
        return ScanResult(
            v.status,
            Layer.MODEL,
            pt,
            score=v.risk,
            reasons=(reason,),
            details={
                "raw_score": v.score,
                "stratum": "path" if v.has_path else "bare",
                "threshold_suspicious": v.threshold_suspicious,
                "threshold_malicious": v.threshold_malicious,
            },
        )


_default: Scanner | None = None
_default_lock = threading.Lock()


def default_scanner() -> Scanner:
    global _default
    with _default_lock:
        if _default is None:
            _default = Scanner()
        return _default


def scan(payload: object, deadline_ms: float | None = None) -> ScanResult:
    """Scan one decoded QR payload. Never raises; never ``SAFE`` on an error."""
    try:
        return default_scanner().scan(payload, deadline_ms)
    except Exception as e:  # e.g. a broken allowlist file at first use
        return ScanResult(
            ScanStatus.UNAVAILABLE,
            Layer.ERROR,
            reasons=("scanner setup failed",),
            error=f"{type(e).__name__}: {e}",
        )
