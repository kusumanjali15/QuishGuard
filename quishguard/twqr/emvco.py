"""EMVCo merchant-presented QR payloads: TLV parsing and CRC.

Format: a sequence of ``ID(2 digits) LENGTH(2 digits) VALUE`` objects. Template
objects (Merchant Account Information ``26``-``51``, Additional Data ``62``,
Language Template ``64``) contain nested TLV objects. The last object is the
CRC ``63`` (length ``04``): CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over
the whole payload up to and including ``6304``, written as 4 upper-case hex digits.

Parsing is strict: a length that runs past the end, a non-numeric ID or length,
or trailing bytes raise ``TLVError``. A structurally valid payload is **not** a
safe payload: it can carry the attacker's own account.
"""

from __future__ import annotations

from dataclasses import dataclass


class TLVError(ValueError):
    """The payload is not a well-formed TLV sequence."""


TEMPLATE_IDS = frozenset({*(f"{i:02d}" for i in range(26, 52)), "62", "64"})

FIELD_NAMES = {
    "00": "payload_format_indicator",
    "01": "point_of_initiation_method",
    "52": "merchant_category_code",
    "53": "transaction_currency",
    "54": "transaction_amount",
    "55": "tip_or_convenience_indicator",
    "56": "convenience_fee_fixed",
    "57": "convenience_fee_percentage",
    "58": "country_code",
    "59": "merchant_name",
    "60": "merchant_city",
    "61": "postal_code",
    "62": "additional_data",
    "63": "crc",
    "64": "merchant_information_language",
}


@dataclass(frozen=True)
class TLV:
    tag: str
    value: str
    children: tuple[TLV, ...] = ()


def crc16_ccitt_false(data: str) -> str:
    """CRC-16/CCITT-FALSE of the UTF-8 bytes, as 4 upper-case hex digits."""
    crc = 0xFFFF
    for b in data.encode("utf-8"):
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return f"{crc:04X}"


def parse_tlv(s: str, nested: bool = True) -> tuple[TLV, ...]:
    """Parse a TLV sequence; templates are parsed one level deep when ``nested``."""
    out: list[TLV] = []
    i = 0
    while i < len(s):
        if i + 4 > len(s):
            raise TLVError(f"truncated object header at position {i}")
        tag, ln = s[i : i + 2], s[i + 2 : i + 4]
        if not (tag.isdigit() and ln.isdigit()):
            raise TLVError(f"non-numeric id or length {tag + ln!r} at position {i}")
        n = int(ln)
        if n == 0:
            raise TLVError(f"zero-length object {tag} at position {i}")
        value = s[i + 4 : i + 4 + n]
        if len(value) != n:
            raise TLVError(f"object {tag} declares {n} characters, {len(value)} remain")
        children: tuple[TLV, ...] = ()
        if nested and tag in TEMPLATE_IDS:
            children = parse_tlv(value, nested=False)
        out.append(TLV(tag, value, children))
        i += 4 + n
    return tuple(out)


def crc_ok(payload: str) -> bool:
    """True if the payload ends in ``6304XXXX`` with the correct CRC."""
    if len(payload) < 8 or payload[-8:-4] != "6304":
        return False
    return crc16_ccitt_false(payload[:-4]) == payload[-4:].upper()


def with_crc(body: str) -> str:
    """Append ``6304`` and the CRC to a payload body."""
    body = body + "6304"
    return body + crc16_ccitt_false(body)


def tlv(tag: str, value: str) -> str:
    """Encode one object (helper for building payloads)."""
    if len(value) > 99:
        raise ValueError("value longer than 99 characters")
    return f"{tag}{len(value):02d}{value}"
