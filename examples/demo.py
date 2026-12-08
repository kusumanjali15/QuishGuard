"""End-to-end demo: make QR images, decode them, scan them, print a table.

    pip install -e ".[decode]"
    python examples/demo.py

Needs a trained model (``scripts/train_l0.py``); without one, link scans report
``UNAVAILABLE`` (by design: a missing model is never SAFE). The links below are
made-up examples; ``.example`` hosts do not exist.
"""

from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quishguard import scan
from quishguard.decode import DecodeError, decode_qr
from quishguard.twqr.synthetic import defective_payload, valid_payload

rng = random.Random(0)
PAYLOADS = [
    ("legitimate link", "https://www.wikipedia.org/wiki/QR_code"),
    ("phishing-style link", "http://secure-login-verify.account-update.example/bank/login?id=8812"),
    ("IP-address link", "http://203.0.113.7/pay/confirm"),
    ("shortened link", "https://bit.ly/3abcXYZ"),
    ("valid payment code", valid_payload(rng)),
    ("payment code, wrong currency", defective_payload(rng, "wrong_currency")),
    ("plain text", "Table 12 - thank you!"),
]


def main() -> int:
    import qrcode

    out = Path(tempfile.mkdtemp(prefix="quishguard_demo_"))
    print(f"{'case':32} {'status':16} {'layer':10} {'ms':>6}  reason")
    for name, payload in PAYLOADS:
        img_path = out / f"{abs(hash(name))}.png"
        qrcode.make(payload).save(img_path)
        try:
            text = decode_qr(img_path)
        except DecodeError as e:
            print(f"{name:32} decode failed: {e}")
            continue
        r = scan(text)
        reason = r.reasons[0] if r.reasons else (r.error or "")
        print(
            f"{name:32} {r.status.value:16} {r.layer.value:10} {r.elapsed_ms or 0:6.2f}  {reason}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
