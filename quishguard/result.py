"""Scan verdicts and the result object returned by ``quishguard.scan``.

Contract: a scan never raises and never reports ``SAFE`` because something went
wrong. Errors, timeouts and missing models become ``UNAVAILABLE``; input that
cannot be analysed becomes ``MALFORMED``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ScanStatus(StrEnum):
    SAFE = "SAFE"
    SUSPICIOUS = "SUSPICIOUS"
    MALICIOUS = "MALICIOUS"
    PAYMENT_PARSED = "PAYMENT_PARSED"
    MALFORMED = "MALFORMED"
    NON_URL_PAYLOAD = "NON_URL_PAYLOAD"
    UNAVAILABLE = "UNAVAILABLE"  # internal error, timeout or missing model: never SAFE


class Layer(StrEnum):
    """Which layer of the pipeline produced the verdict."""

    INPUT = "input"
    ROUTER = "router"
    PAYMENT = "payment"
    ALLOWLIST = "allowlist"
    MODEL = "model"
    ERROR = "error"


@dataclass(frozen=True)
class ScanResult:
    status: ScanStatus
    layer: Layer
    payload_type: str | None = None
    score: float | None = None
    reasons: tuple[str, ...] = ()
    payment: dict[str, Any] | None = None
    error: str | None = None
    elapsed_ms: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_safe(self) -> bool:
        return self.status is ScanStatus.SAFE

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "layer": self.layer.value,
            "payload_type": self.payload_type,
            "score": self.score,
            "reasons": list(self.reasons),
            "payment": self.payment,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
            "details": self.details,
        }
