"""URL normalisation shared by the lexical features, the dataset builder and the encoder.

``normalize_url`` removes the parts of a URL that mostly record *how a dataset
wrote the URL* rather than *where it points*. In our data these "format" traits
(scheme, ``www.``, explicit port, trailing slash, tracking parameters) differ by
source far more than by class, so a model that sees them learns which dataset a
URL came from. They are kept out of the main feature set (see ``lexical.py``)
and are available separately for the shortcut ablation via ``format_traits``.

The normalised form is ``host[/path][?query]``:

- scheme removed (``https://``, ``http://``, any ``scheme://``);
- host lower-cased, IDN hosts converted to punycode, ``www.`` prefix removed,
  explicit port removed; userinfo (``user@``) is kept because it is a real
  phishing trick, not a format trait;
- fragment removed; a path of only ``/`` removed;
- tracking parameters (``utm_*``, ``fbclid``, ``gclid`` ...) removed from the query.

Pure functions only; no network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode

TRACKING_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "gbraid",
        "wbraid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "yclid",
        "_ga",
        "_gl",
        "ref_src",
    }
)
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_PORT = re.compile(r":\d{1,5}$")


def _is_tracking(key: str) -> bool:
    k = key.lower()
    return k.startswith("utm_") or k in TRACKING_PARAMS


def _to_ascii_host(host: str) -> str:
    try:
        host.encode("ascii")
        return host
    except UnicodeEncodeError:
        pass
    labels = []
    for label in host.split("."):
        try:
            label.encode("ascii")
            labels.append(label)
        except UnicodeEncodeError:
            try:
                labels.append("xn--" + label.encode("punycode").decode("ascii"))
            except UnicodeError:
                labels.append(label)
    return ".".join(labels)


@dataclass(frozen=True)
class SplitURL:
    """Components of an already-normalised URL."""

    userinfo: str
    host: str
    path: str  # starts with "/" or is empty
    query: str  # without the leading "?"


def split_normalized(norm: str) -> SplitURL:
    """Split ``host[/path][?query]`` (the output of ``normalize_url``)."""
    rest, _, query = norm.partition("?")
    slash = rest.find("/")
    authority, path = (rest, "") if slash < 0 else (rest[:slash], rest[slash:])
    userinfo, at, host = authority.rpartition("@")
    if not at:
        userinfo, host = "", authority
    return SplitURL(userinfo=userinfo, host=host, path=path, query=query)


def normalize_url(url: str) -> str:
    """Normalised ``host[/path][?query]``; ``""`` if there is no host."""
    s = url.strip()
    if not s:
        return ""
    s = s.split("#", 1)[0]
    m = _SCHEME.match(s)
    if m:
        s = s[m.end() :]
    s = s.lstrip("/")
    q_at = s.find("?")
    rest, query = (s, "") if q_at < 0 else (s[:q_at], s[q_at + 1 :])
    slash = rest.find("/")
    authority, path = (rest, "") if slash < 0 else (rest[:slash], rest[slash:])
    userinfo, at, host = authority.rpartition("@")
    if not at:
        userinfo, host = "", authority
    host = _PORT.sub("", host.strip().lower()).rstrip(".")
    host = _to_ascii_host(host)
    if host.startswith("www."):
        host = host[4:]
    if not host:
        return ""
    if path == "/":
        path = ""
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        kept = [(k, v) for k, v in pairs if not _is_tracking(k)]
        if len(kept) != len(pairs):
            query = urlencode(kept)
    out = (userinfo + "@" if at else "") + host + path
    return out + ("?" + query if query else "")


def format_traits(url: str) -> dict[str, float]:
    """The format traits removed by ``normalize_url`` (ablation features only)."""
    s = url.strip()
    m = _SCHEME.match(s)
    scheme = s[: m.end() - 3].lower() if m else ""
    rest = s[m.end() :] if m else s
    authority = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    host = authority.rpartition("@")[2].lower()
    path_q = rest[len(authority) :].split("#", 1)[0]
    path = path_q.split("?", 1)[0]
    return {
        "fmt_https": float(scheme == "https"),
        "fmt_www": float(host.startswith("www.")),
        "fmt_trailing_slash": float(path.endswith("/")),
        "fmt_port": float(bool(_PORT.search(host))),
    }
