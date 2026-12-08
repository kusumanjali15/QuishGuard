from __future__ import annotations

import pytest

from quishguard.features.lexical import (
    MAIN_FEATURES,
    feature_spec_tag,
    features_frame,
    main_features,
    registered_domain,
    shannon_entropy,
    tld_feature,
)
from quishguard.features.normalize import format_traits, normalize_url, split_normalized


@pytest.mark.parametrize(
    ("raw", "norm"),
    [
        ("https://example.com/login?next=1", "example.com/login?next=1"),
        ("https://www.example.org/", "example.org"),
        ("HTTP://WWW.Example.COM:8080/A/b", "example.com/A/b"),
        ("example.com/path#frag", "example.com/path"),
        ("https://a.com/x?utm_source=q&id=2&fbclid=z", "a.com/x?id=2"),
        ("https://a.com/?utm_medium=x", "a.com"),
        ("https://user@evil.com/p", "user@evil.com/p"),
        ("https://bücher.de/", "xn--bcher-kva.de"),
        ("https://", ""),
        ("   ", ""),
    ],
)
def test_normalize(raw: str, norm: str) -> None:
    assert normalize_url(raw) == norm


def test_normalize_is_idempotent() -> None:
    for u in ["https://www.a.com/x/?utm_x=1&b=2", "b.org", "http://1.2.3.4:80/a"]:
        n = normalize_url(u)
        assert normalize_url(n) == n


def test_split_normalized() -> None:
    p = split_normalized("u@a.b.com/x/y?q=1")
    assert (p.userinfo, p.host, p.path, p.query) == ("u", "a.b.com", "/x/y", "q=1")


def test_format_traits_are_removed_from_main_features() -> None:
    a, b = "https://www.example.com:443/", "example.com"
    assert format_traits(a) == {
        "fmt_https": 1.0,
        "fmt_www": 1.0,
        "fmt_trailing_slash": 1.0,
        "fmt_port": 1.0,
    }
    assert main_features(a) == main_features(b)


def test_main_features_layout() -> None:
    f = main_features("https://secure-login.paypal.com.verify.xyz/account/update?id=1&x=2")
    assert tuple(f) == MAIN_FEATURES and len(f) == 28
    assert all(isinstance(v, float) for v in f.values())
    assert f["has_path"] == 1.0 and f["has_query"] == 1.0
    assert f["query_params"] == 2.0 and f["path_depth"] == 2.0
    assert f["sensitive_tokens"] == 2  # account, update (host words are not counted)
    assert f["subdomain_count"] == 3.0  # secure-login.paypal.com under verify.xyz
    assert f["host_hyphens"] == 1.0


def test_flags() -> None:
    assert main_features("http://192.168.1.10/login")["has_ip_host"] == 1.0
    assert main_features("xn--pple-43d.com")["has_punycode"] == 1.0
    assert main_features("https://bank.com@evil.ru/")["has_at"] == 1.0
    bare = main_features("https://www.example.org/")
    assert bare["has_path"] == 0.0 and bare["has_query"] == 0.0


def test_entropy() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("ab") == pytest.approx(1.0)


def test_frame_and_tag() -> None:
    df = features_frame(["a.com", "b.org/x"])
    assert list(df.columns) == list(MAIN_FEATURES) and df.shape == (2, 28)
    assert feature_spec_tag() == feature_spec_tag() and feature_spec_tag().startswith("lexical")


def test_registered_domain_and_tld() -> None:
    assert registered_domain("https://a.b.example.com.tw/x") == "example.com.tw"
    assert registered_domain("example.co.uk") == "example.co.uk"
    assert registered_domain("http://10.0.0.1/a") == "10.0.0.1"
    assert tld_feature("https://x.example.com.tw/") == "com.tw"
