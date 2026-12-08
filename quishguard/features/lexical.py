"""The 28 lexical URL features of the Tier-1 (L0) model.

Every feature is a pure function of ``normalize_url(url)``: no network, no label,
no source column. Excluded on purpose (they measure *which dataset* a URL came
from more than whether it is phishing; see the README, "Evaluation protocol"):

- the TLD / public suffix (ablation only, ``tld_feature``);
- format traits: scheme, ``www.``, trailing slash, explicit port
  (ablation only, ``normalize.format_traits``).

Feature list (``MAIN_FEATURES`` order), one line of rationale each:

- ``url_length``: long URLs can hide the real destination.
- ``host_length``: phishing hosts often stack brand words and subdomains.
- ``path_length``, ``query_length``: size of the parts after the host.
- ``host_dots``: ``paypal.com.verify-login.xyz`` style subdomain stacking.
- ``subdomain_count``: labels left of the registered domain.
- ``host_digit_ratio``: generated hosts carry digit runs brand names rarely do.
- ``host_hyphens``: ``brand-secure-login.com`` style hosts.
- ``path_depth``: number of non-empty path segments.
- ``query_params``: number of query parameters.
- ``path_digit_ratio``: digits in the path (ids, tokens).
- ``count_at``, ``count_hyphen``, ``count_underscore``, ``count_percent``,
  ``count_equal``, ``count_ampersand``, ``count_question``, ``count_hash``:
  special characters used for obfuscation (``count_hash`` is 0 after
  normalisation removes fragments; kept so the 28-column layout is stable).
- ``has_ip_host``: links to a bare IP address.
- ``has_punycode``: ``xn--`` labels (IDN look-alikes).
- ``has_at``: ``user@host`` trick; browsers ignore everything before ``@``.
- ``host_entropy``, ``path_entropy``: Shannon entropy (bits per character).
- ``longest_host_label``: very long random labels.
- ``sensitive_tokens``: count of social-engineering words in path and query.
- ``has_path``, ``has_query``: whether a path / query string is present.
  ``has_path`` also selects the threshold stratum (path-bearing vs bare).
"""

from __future__ import annotations

import hashlib
import ipaddress
import math
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache

import pandas as pd
import tldextract

from quishguard.features.normalize import normalize_url, split_normalized

FEATURE_SET_NAME = "lexical-main-v1"
NORMALIZATION_VERSION = "norm-v1"

MAIN_FEATURES: tuple[str, ...] = (
    "url_length",
    "host_length",
    "path_length",
    "query_length",
    "host_dots",
    "subdomain_count",
    "host_digit_ratio",
    "host_hyphens",
    "path_depth",
    "query_params",
    "path_digit_ratio",
    "count_at",
    "count_hyphen",
    "count_underscore",
    "count_percent",
    "count_equal",
    "count_ampersand",
    "count_question",
    "count_hash",
    "has_ip_host",
    "has_punycode",
    "has_at",
    "host_entropy",
    "path_entropy",
    "longest_host_label",
    "sensitive_tokens",
    "has_path",
    "has_query",
)
assert len(MAIN_FEATURES) == 28

SENSITIVE_TOKENS: tuple[str, ...] = (
    "login",
    "signin",
    "verify",
    "account",
    "update",
    "secure",
    "bank",
    "pay",
    "confirm",
    "password",
    "wallet",
)

# Offline public-suffix extractor: the snapshot bundled with tldextract, never a
# download (the scan path must not touch the network).
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def feature_spec_tag() -> str:
    """Version tag of the feature layout; models record it and refuse a mismatch."""
    key = "|".join(
        [
            FEATURE_SET_NAME,
            NORMALIZATION_VERSION,
            ",".join(MAIN_FEATURES),
            ",".join(SENSITIVE_TOKENS),
        ]
    )
    return f"{FEATURE_SET_NAME}:{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def is_ip_host(host: str) -> bool:
    h = host.strip("[]")
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        pass
    # dotted forms browsers still accept, e.g. 0x7f.1 or 3232235777
    return h.isdigit() and len(h) >= 8


@lru_cache(maxsize=65536)
def _subdomain_count(host: str) -> int:
    if is_ip_host(host):
        return 0
    sub = _EXTRACT(host).subdomain
    return len([x for x in sub.split(".") if x]) if sub else 0


def _features_of_normalized(norm: str) -> dict[str, float]:
    p = split_normalized(norm)
    host, path, query = p.host, p.path, p.query
    labels = [x for x in host.split(".") if x]
    pq = (path + "?" + query).lower()
    q_pairs = [x for x in query.split("&") if x] if query else []
    f: dict[str, float] = {
        "url_length": len(norm),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "host_dots": host.count("."),
        "subdomain_count": _subdomain_count(host),
        "host_digit_ratio": _ratio(sum(c.isdigit() for c in host), len(host)),
        "host_hyphens": host.count("-"),
        "path_depth": len([s for s in path.split("/") if s]),
        "query_params": len(q_pairs),
        "path_digit_ratio": _ratio(sum(c.isdigit() for c in path), len(path)),
        "count_at": norm.count("@"),
        "count_hyphen": norm.count("-"),
        "count_underscore": norm.count("_"),
        "count_percent": norm.count("%"),
        "count_equal": norm.count("="),
        "count_ampersand": norm.count("&"),
        "count_question": norm.count("?"),
        "count_hash": norm.count("#"),
        "has_ip_host": is_ip_host(host),
        "has_punycode": any(lb.startswith("xn--") for lb in labels),
        "has_at": "@" in norm,
        "host_entropy": shannon_entropy(host),
        "path_entropy": shannon_entropy(path),
        "longest_host_label": max((len(lb) for lb in labels), default=0),
        "sensitive_tokens": sum(pq.count(t) for t in SENSITIVE_TOKENS),
        "has_path": bool(path),
        "has_query": bool(query),
    }
    return {k: float(f[k]) for k in MAIN_FEATURES}


def main_features(url: str) -> dict[str, float]:
    """The 28 main features of a raw URL, in ``MAIN_FEATURES`` order."""
    return _features_of_normalized(normalize_url(url))


def features_frame(urls: Iterable[str]) -> pd.DataFrame:
    """``main_features`` for many URLs, as a float64 frame with ``MAIN_FEATURES`` columns."""
    rows = [main_features(u) for u in urls]
    return pd.DataFrame(rows, columns=list(MAIN_FEATURES)).astype("float64")


def registered_domain(url_or_host: str) -> str:
    """Registered domain (eTLD+1) of a URL or host; the host itself for IPs / unknowns."""
    norm = normalize_url(url_or_host) if "/" in url_or_host or "?" in url_or_host else url_or_host
    host = split_normalized(norm).host if norm else ""
    if not host or is_ip_host(host):
        return host
    ext = _EXTRACT(host)
    return ext.top_domain_under_public_suffix or host


def tld_feature(url: str) -> str:
    """Public suffix of the host (used only by the TLD baseline and ablation)."""
    host = split_normalized(normalize_url(url)).host
    return "" if is_ip_host(host) else _EXTRACT(host).suffix
