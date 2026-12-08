"""Seeded synthetic EMVCo/TWQR test payloads (no real merchant's code is used).

``valid_payload`` builds a spec-compliant Taiwan payload. ``defective_payload``
applies one defect class and, except for the CRC defects, recomputes a correct
CRC, so a checksum-only validator accepts it. That is the point of the test:
a correct checksum does not make a payload valid.
"""

from __future__ import annotations

import random

from quishguard.twqr.emvco import tlv, with_crc

DEFECTS: tuple[str, ...] = (
    "bad_crc",
    "missing_crc",
    "wrong_currency",
    "wrong_country",
    "bad_amount",
    "missing_merchant_account",
    "missing_mcc",
    "bad_initiation",
    "name_too_long",
    "pfi_not_first",
    "duplicate_tag",
    "truncated_length",
    "non_numeric_length",
    "zero_amount",
)

_NAMES = ["TAIPEI CAFE", "XINYI BOOKS", "DAAN FRUIT", "TAICHUNG NOODLE", "KAOHSIUNG TEA"]
_CITIES = ["TAIPEI", "TAICHUNG", "KAOHSIUNG", "TAINAN", "HSINCHU"]
_MCC = ["5812", "5411", "5942", "5499", "5814"]


def _fields(rng: random.Random) -> dict[str, str]:
    acct = tlv("00", "TW.SYNTHETIC.PAY") + tlv("01", f"{rng.randrange(10**11, 10**12)}")
    f = {
        "00": "01",
        "01": rng.choice(["11", "12"]),
        "26": acct,
        "52": rng.choice(_MCC),
        "53": "901",
        "58": "TW",
        "59": rng.choice(_NAMES),
        "60": rng.choice(_CITIES),
    }
    if f["01"] == "12":
        f["54"] = f"{rng.randrange(1, 50000)}" + rng.choice(["", f".{rng.randrange(10, 100)}"])
    return f


_ORDER = ("00", "01", "26", "52", "53", "54", "58", "59", "60")


def _body(f: dict[str, str], order: tuple[str, ...] = _ORDER) -> str:
    return "".join(tlv(t, f[t]) for t in order if t in f)


def valid_payload(rng: random.Random) -> str:
    return with_crc(_body(_fields(rng)))


def defective_payload(rng: random.Random, defect: str) -> str:
    f = _fields(rng)
    if defect == "bad_crc":
        p = valid_payload(rng)
        last = p[-1]
        return p[:-1] + ("0" if last != "0" else "1")
    if defect == "missing_crc":
        return _body(f)
    if defect == "wrong_currency":
        f["53"] = rng.choice(["840", "156", "392"])
    elif defect == "wrong_country":
        f["58"] = rng.choice(["CN", "US", "HK"])
    elif defect == "bad_amount":
        f["54"] = rng.choice(["12,50", "1.234", "abc", "-50", "1e3"])
    elif defect == "zero_amount":
        f["54"] = rng.choice(["0", "0.00"])
    elif defect == "missing_merchant_account":
        del f["26"]
    elif defect == "missing_mcc":
        del f["52"]
    elif defect == "bad_initiation":
        f["01"] = rng.choice(["10", "13", "99"])
    elif defect == "name_too_long":
        f["59"] = "MERCHANT " + "X" * rng.randrange(17, 40)
    elif defect == "pfi_not_first":
        return with_crc(_body(f, ("01", "00", *_ORDER[2:])))
    elif defect == "duplicate_tag":
        return with_crc(_body(f) + tlv("59", rng.choice(_NAMES)))
    elif defect in ("truncated_length", "non_numeric_length"):
        head = _body(f, tuple(t for t in _ORDER if t not in ("59", "60")))
        name, tail = f["59"], tlv("60", f["60"])
        # "99": the declared length runs past the end; "1A": not a number
        ln = "99" if defect == "truncated_length" else "1A"
        return with_crc(head + "59" + ln + name + tail)
    else:
        raise ValueError(f"unknown defect {defect!r}")
    return with_crc(_body(f))


def make_set(n_valid: int = 600, n_defective: int = 1400, seed: int = 0) -> list[dict[str, str]]:
    """Rows ``{"payload", "kind", "defect"}``; defects cycle through ``DEFECTS``."""
    rng = random.Random(seed)
    rows = [{"payload": valid_payload(rng), "kind": "valid", "defect": ""} for _ in range(n_valid)]
    for i in range(n_defective):
        d = DEFECTS[i % len(DEFECTS)]
        rows.append({"payload": defective_payload(rng, d), "kind": "defective", "defect": d})
    return rows
