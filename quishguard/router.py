"""Tier 0: rule-based payload router.

Decides *what kind* of content a decoded QR payload is before any model runs,
so the right branch handles it:

- ``EMVCO_PAYMENT``: starts with the EMVCo Payload Format Indicator ``000201``, or
  has the EMVCo CRC trailer ``6304XXXX`` (so a reordered code is still checked);
- ``TWQRP_PAYMENT``: the Taiwan ``TWQRP://`` payment format (recognised only);
- ``SHORTENED_URL``: a web link on a known URL-shortener host (destination hidden);
- ``URL``: any other web link (``http(s)://`` or a bare ``host.tld/...``);
- ``NON_URL``: anything else (text, tokens, ``tel:``, ``mailto:``, app schemes ...);
- ``EMPTY``: nothing but whitespace.

Pure function, no network: a shortened link is never expanded.
"""

from __future__ import annotations

import re
from enum import StrEnum

from quishguard.features.lexical import is_ip_host, registered_domain
from quishguard.features.normalize import normalize_url, split_normalized


class PayloadType(StrEnum):
    EMVCO_PAYMENT = "EMVCO_PAYMENT"
    TWQRP_PAYMENT = "TWQRP_PAYMENT"
    SHORTENED_URL = "SHORTENED_URL"
    URL = "URL"
    NON_URL = "NON_URL"
    EMPTY = "EMPTY"


# Configurable: extend with ``add_shorteners``.
SHORTENER_DOMAINS: set[str] = {
    "bit.ly",
    "bitly.com",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "cutt.ly",
    "rebrand.ly",
    "shorturl.at",
    "rb.gy",
    "t.ly",
    "tiny.cc",
    "s.id",
    "lihi.cc",
    "lihi1.cc",
    "lihi.io",
    "reurl.cc",
    "pse.is",
    "ppt.cc",
    "0rz.tw",
    "tinyurl.tw",
    "lin.ee",
}

_WEB_SCHEME = re.compile(r"^(https?)://", re.IGNORECASE)
_OTHER_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:")
_PORT_AFTER_COLON = re.compile(r"^\d{1,5}(?:[/?#]|$)")
_HOSTLIKE = re.compile(
    r"^(?:[^\s/@]+@)?(?:[a-z0-9¡-￿](?:[a-z0-9¡-￿\-]{0,62})\.)+"
    r"(?:[a-z¡-￿]{2,63}|xn--[a-z0-9\-]{2,59})(?::\d{1,5})?(?:[/?#]|$)",
    re.IGNORECASE,
)
_IPLIKE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?:[/?#]|$)")


def add_shorteners(domains: list[str]) -> None:
    SHORTENER_DOMAINS.update(d.strip().lower() for d in domains if d.strip())


def _is_web_url(s: str) -> bool:
    if _WEB_SCHEME.match(s):
        return bool(normalize_url(s))
    m = _OTHER_SCHEME.match(s)
    if m and not _PORT_AFTER_COLON.match(s[m.end() :]):
        return False  # tel:, mailto:, WIFI:, intent:, app schemes ...
    if any(c.isspace() for c in s):
        return False
    return bool(_HOSTLIKE.match(s) or _IPLIKE.match(s))


def route(payload: str) -> PayloadType:
    """Classify a decoded payload. Never raises for a ``str``."""
    s = payload.strip()
    if not s:
        return PayloadType.EMPTY
    if s.startswith("000201") or (s[:4].isdigit() and len(s) >= 12 and s[-8:-4] == "6304"):
        return PayloadType.EMVCO_PAYMENT  # PFI first, or an EMVCo-style CRC trailer
    if s.upper().startswith("TWQRP://"):
        return PayloadType.TWQRP_PAYMENT
    if not _is_web_url(s):
        return PayloadType.NON_URL
    host = split_normalized(normalize_url(s)).host
    if (
        host
        and not is_ip_host(host)
        and (host in SHORTENER_DOMAINS or registered_domain(host) in SHORTENER_DOMAINS)
    ):
        return PayloadType.SHORTENED_URL
    return PayloadType.URL
