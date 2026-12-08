from __future__ import annotations

import pytest

from quishguard.router import PayloadType, route
from quishguard.twqr.emvco import TLVError, crc16_ccitt_false, crc_ok, parse_tlv, tlv, with_crc
from quishguard.twqr.payment_checks import check_payment, checksum_only
from quishguard.twqr.synthetic import DEFECTS, make_set


@pytest.mark.parametrize(
    ("payload", "kind"),
    [
        ("", PayloadType.EMPTY),
        ("   ", PayloadType.EMPTY),
        ("https://example.com/a", PayloadType.URL),
        ("example.com.tw/login", PayloadType.URL),
        ("http://192.168.0.1/x", PayloadType.URL),
        ("10.0.0.1:8080/admin", PayloadType.URL),
        ("https://bit.ly/abc", PayloadType.SHORTENED_URL),
        ("reurl.cc/xyz", PayloadType.SHORTENED_URL),
        ("000201010211" + "26", PayloadType.EMVCO_PAYMENT),
        ("TWQRP://payment?x=1", PayloadType.TWQRP_PAYMENT),
        ("hello world", PayloadType.NON_URL),
        ("tel:+886212345678", PayloadType.NON_URL),
        ("mailto:a@b.com", PayloadType.NON_URL),
        ("WIFI:S:home;T:WPA;P:pw;;", PayloadType.NON_URL),
        ("123456", PayloadType.NON_URL),
        ("1234.example.com/a", PayloadType.URL),
    ],
)
def test_route(payload: str, kind: PayloadType) -> None:
    assert route(payload) is kind


def test_crc_known_vector() -> None:
    # CRC-16/CCITT-FALSE check value for "123456789" is 29B1
    assert crc16_ccitt_false("123456789") == "29B1"


def _valid() -> str:
    acct = tlv("00", "TW.SYNTHETIC.PAY") + tlv("01", "123456789012")
    body = (
        tlv("00", "01")
        + tlv("01", "12")
        + tlv("26", acct)
        + tlv("52", "5812")
        + tlv("53", "901")
        + tlv("54", "150")
        + tlv("58", "TW")
        + tlv("59", "TAIPEI CAFE")
        + tlv("60", "TAIPEI")
    )
    return with_crc(body)


def test_valid_payload() -> None:
    p = _valid()
    assert crc_ok(p)
    rep = check_payment(p)
    assert rep.valid and rep.crc_valid and not rep.defects
    assert rep.fields["merchant_name"] == "TAIPEI CAFE"
    assert rep.fields["merchant_accounts"][0]["fields"]["00"] == "TW.SYNTHETIC.PAY"
    assert "not proof" in rep.to_dict()["note"]


def test_parse_errors() -> None:
    with pytest.raises(TLVError):
        parse_tlv("0002")
    with pytest.raises(TLVError):
        parse_tlv("00A201")
    with pytest.raises(TLVError):
        parse_tlv("000501")


def test_crc_tamper_detected() -> None:
    p = _valid()
    tampered = p.replace("TAIPEI CAFE", "TAIPEI CAFF")
    rep = check_payment(tampered)
    assert not rep.valid and not rep.crc_valid


def test_taiwan_policy() -> None:
    acct = tlv("00", "X") + tlv("01", "1")
    body = (
        tlv("00", "01")
        + tlv("26", acct)
        + tlv("52", "5812")
        + tlv("53", "840")
        + tlv("58", "US")
        + tlv("59", "SHOP")
        + tlv("60", "NYC")
    )
    p = with_crc(body)
    assert check_payment(p, policy=None).valid
    rep = check_payment(p)
    assert not rep.valid and len([d for d in rep.defects if d.startswith("Taiwan")]) == 2


def test_synthetic_set_is_separated() -> None:
    rows = make_set(60, 140, seed=3)
    valid = [r for r in rows if r["kind"] == "valid"]
    bad = [r for r in rows if r["kind"] == "defective"]
    assert all(check_payment(r["payload"]).valid for r in valid)
    rejected = [r for r in bad if not check_payment(r["payload"]).valid]
    assert len(rejected) == len(bad), [r["defect"] for r in bad if r not in rejected]
    assert {r["defect"] for r in bad} == set(DEFECTS)
    # a checksum-only validator accepts every defect that kept a correct CRC
    acc = [r for r in bad if checksum_only(r["payload"])]
    assert {r["defect"] for r in acc} == set(DEFECTS) - {"bad_crc", "missing_crc"}
