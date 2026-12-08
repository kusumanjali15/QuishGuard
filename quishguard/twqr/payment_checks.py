"""Payment branch: structural EMVCo checks plus a Taiwan policy.

``check_payment`` returns every defect it finds, not just the first. A payload
with no defects is reported as *structurally valid*; that says nothing about
whether the payee is genuine (a well-formed code can carry the attacker's own
account). The scan therefore reports ``PAYMENT_PARSED``, never ``SAFE``, for it.

Checks
------
Structure (EMVCo merchant-presented mode):
  - parses as TLV (``emvco.parse_tlv``); no duplicate top-level IDs;
  - ``00`` first, value ``01``; ``63`` last, length 4, correct CRC;
  - ``01`` (if present) is ``11`` (static) or ``12`` (dynamic);
  - at least one Merchant Account Information template (``26``-``51``);
  - required ``52`` (4 digits), ``53`` (3 digits), ``58`` (2 letters),
    ``59`` (1-25 chars), ``60`` (1-15 chars);
  - ``54`` (if present) is a positive decimal with at most 2 decimals, <= 13 chars.
Taiwan policy (``policy="TW"``):
  - currency ``901`` (TWD) and country ``TW``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from quishguard.twqr.emvco import FIELD_NAMES, TLVError, crc16_ccitt_false, parse_tlv

_AMOUNT = re.compile(r"^(?:0|[1-9]\d*)(?:\.\d{1,2})?$")
MAI_IDS = frozenset(f"{i:02d}" for i in range(26, 52))


@dataclass(frozen=True)
class PaymentReport:
    valid: bool
    defects: tuple[str, ...]
    fields: dict[str, Any] = field(default_factory=dict)
    crc_valid: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "structurally_valid": self.valid,
            "defects": list(self.defects),
            "crc_valid": self.crc_valid,
            "fields": self.fields,
            "note": "structural validity is not proof of a genuine payee",
        }


def _crc_status(payload: str) -> tuple[bool, str | None]:
    if len(payload) < 8 or payload[-8:-4] != "6304":
        return False, "CRC object 63 missing or not last with length 04"
    expected = crc16_ccitt_false(payload[:-4])
    got = payload[-4:]
    if got != expected:
        return False, f"CRC mismatch (payload {got}, computed {expected})"
    return True, None


def check_payment(payload: str, policy: str | None = "TW") -> PaymentReport:
    """Validate an EMVCo payload; never raises for a ``str``."""
    defects: list[str] = []
    crc_valid, crc_err = _crc_status(payload)
    if crc_err:
        defects.append(crc_err)
    try:
        objs = parse_tlv(payload)
    except TLVError as e:
        return PaymentReport(False, (*defects, f"malformed TLV: {e}"), {}, crc_valid)

    tags = [o.tag for o in objs]
    dup = sorted({t for t in tags if tags.count(t) > 1})
    if dup:
        defects.append(f"duplicate top-level IDs {dup}")
    top = {o.tag: o for o in objs}
    val = {t: o.value for t, o in top.items()}

    if not tags or tags[0] != "00" or val.get("00") != "01":
        defects.append("payload format indicator 00 must come first with value 01")
    if tags and tags[-1] != "63":
        defects.append("CRC object 63 is not the last object")
    if "01" in val and val["01"] not in ("11", "12"):
        defects.append(f"point of initiation 01 must be 11 or 12, got {val['01']!r}")
    accounts = [o for o in objs if o.tag in MAI_IDS]
    if not accounts:
        defects.append("no merchant account information (IDs 26-51)")
    for o in accounts:
        sub = {c.tag: c.value for c in o.children}
        if "00" not in sub:
            defects.append(f"merchant account {o.tag} has no globally unique identifier (00)")
    if not re.fullmatch(r"\d{4}", val.get("52", "")):
        defects.append("merchant category code 52 missing or not 4 digits")
    if not re.fullmatch(r"\d{3}", val.get("53", "")):
        defects.append("transaction currency 53 missing or not 3 digits")
    if "54" in val:
        amt = val["54"]
        if len(amt) > 13 or not _AMOUNT.match(amt) or float(amt) <= 0:
            defects.append(f"transaction amount 54 invalid: {amt!r}")
    if not re.fullmatch(r"[A-Z]{2}", val.get("58", "")):
        defects.append("country code 58 missing or not 2 upper-case letters")
    if not 1 <= len(val.get("59", "")) <= 25:
        defects.append("merchant name 59 missing or longer than 25 characters")
    if not 1 <= len(val.get("60", "")) <= 15:
        defects.append("merchant city 60 missing or longer than 15 characters")
    if policy == "TW":
        if val.get("53") not in (None, "901") and "53" in val:
            defects.append(f"Taiwan policy: currency must be 901 (TWD), got {val['53']!r}")
        if "58" in val and val["58"] != "TW":
            defects.append(f"Taiwan policy: country must be TW, got {val['58']!r}")

    fields: dict[str, Any] = {FIELD_NAMES.get(t, f"id_{t}"): v for t, v in val.items()}
    fields["merchant_accounts"] = [
        {"id": o.tag, "fields": {c.tag: c.value for c in o.children}} for o in accounts
    ]
    return PaymentReport(not defects, tuple(defects), fields, crc_valid)


def checksum_only(payload: str) -> bool:
    """Baseline validator that only checks the CRC (for the evaluation)."""
    return _crc_status(payload)[0]
