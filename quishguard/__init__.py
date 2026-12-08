"""QuishGuard: offline QR-code phishing (quishing) detection for payment apps.

    from quishguard import scan
    result = scan("https://example.com/login")
    result.status   # ScanStatus.SAFE / SUSPICIOUS / MALICIOUS / PAYMENT_PARSED / ...

``scan`` never raises and never returns ``SAFE`` because of an error.
"""

from quishguard.result import Layer, ScanResult, ScanStatus
from quishguard.router import PayloadType, route
from quishguard.scan import Scanner, scan

__version__ = "1.0.0"

__all__ = [
    "Layer",
    "PayloadType",
    "ScanResult",
    "ScanStatus",
    "Scanner",
    "__version__",
    "route",
    "scan",
]
