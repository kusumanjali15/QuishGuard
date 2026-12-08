"""Allowlist layer: confirmed institution domains (banks, government, payment).

A link matches only when its host *is* an allowlisted registered domain or a
subdomain of it, decided with the public suffix list (offline snapshot):

- case-insensitive; IDN hosts compared in punycode; ports ignored;
- userinfo is ignored, so ``https://bank.com.tw@evil.com`` is judged as ``evil.com``;
- lookalikes do not match: ``bank.com.tw.evil.com``, ``bank-secure.com``,
  ``bankcom.tw``;
- an entry whose suffix is a private / hosting-platform suffix (``github.io``,
  ``web.app`` ...) is refused, because anyone can register a subdomain there.

The seed list lives in a CSV that is **not** committed
(``data/manual/allowlist.csv``, columns ``domain,category,name``). Add domains
with ``Allowlist.add`` or by editing the CSV; only add domains you have verified.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import tldextract

from quishguard.features.lexical import is_ip_host
from quishguard.features.normalize import normalize_url, split_normalized

_PSL = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "manual" / "allowlist.csv"


class AllowlistError(ValueError):
    """An entry cannot be added to the allowlist."""


@dataclass(frozen=True)
class AllowlistMatch:
    domain: str
    category: str
    name: str
    match_type: str  # "exact" or "subdomain"


def _host_of(url: str) -> str:
    norm = normalize_url(url)
    return split_normalized(norm).host if norm else ""


def _canonical_domain(domain: str) -> str:
    host = _host_of(domain)
    if not host or is_ip_host(host):
        raise AllowlistError(f"not a domain name: {domain!r}")
    ext = _PSL(host)
    if not ext.suffix or not ext.domain:
        raise AllowlistError(f"no registrable domain in {domain!r}")
    if ext.is_private:
        raise AllowlistError(f"{domain!r} is under a hosting-platform suffix ({ext.suffix})")
    rd = f"{ext.domain}.{ext.suffix}"
    if host != rd:
        raise AllowlistError(f"{domain!r} is not a registered domain (use {rd!r})")
    return rd


class Allowlist:
    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, str]] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, domain: str, category: str = "other", name: str = "") -> str:
        rd = _canonical_domain(domain)
        self._entries[rd] = (category, name)
        return rd

    @classmethod
    def from_csv(cls, path: str | Path = DEFAULT_PATH) -> Allowlist:
        """Load ``domain,category,name`` rows; a missing file gives an empty list."""
        al = cls()
        p = Path(path)
        if not p.exists():
            return al
        with p.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                d = (row.get("domain") or "").strip()
                if d and not d.startswith("#"):
                    al.add(
                        d, (row.get("category") or "other").strip(), (row.get("name") or "").strip()
                    )
        return al

    def match(self, url: str) -> AllowlistMatch | None:
        host = _host_of(url)
        if not host or is_ip_host(host) or not self._entries:
            return None
        ext = _PSL(host)
        if ext.is_private or not ext.domain:
            return None
        rd = f"{ext.domain}.{ext.suffix}"
        hit = self._entries.get(rd)
        if hit is None:
            return None
        if host != rd and not host.endswith("." + rd):
            return None
        return AllowlistMatch(rd, hit[0], hit[1], "exact" if host == rd else "subdomain")
