"""Payment branch on synthetic EMVCo/TWQR codes vs a checksum-only validator.

    python scripts/evaluate_payment_branch.py [--valid 600 --defective 1400 --seed 0]

Writes ``data/results/payment_branch.json`` and prints acceptance per defect class.
The codes are synthetic (no real merchant's code); results show structural
checking only, not payee authenticity.
"""

from __future__ import annotations

import argparse
from collections import Counter

from common import RESULTS, make_logger, write_json

from quishguard.twqr.payment_checks import check_payment, checksum_only
from quishguard.twqr.synthetic import make_set

log = make_logger("payment")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--valid", type=int, default=600)
    ap.add_argument("--defective", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rows = make_set(a.valid, a.defective, a.seed)
    valid = [r for r in rows if r["kind"] == "valid"]
    bad = [r for r in rows if r["kind"] == "defective"]
    acc_valid = sum(check_payment(r["payload"]).valid for r in valid)
    acc_bad = [r for r in bad if check_payment(r["payload"]).valid]
    crc_bad = [r for r in bad if checksum_only(r["payload"])]
    per = Counter(r["defect"] for r in bad)
    per_crc = Counter(r["defect"] for r in crc_bad)
    res = {
        "valid_codes": len(valid),
        "defective_codes": len(bad),
        "payment_branch_accepts_valid": acc_valid,
        "payment_branch_accepts_defective": len(acc_bad),
        "checksum_only_accepts_defective": len(crc_bad),
        "checksum_only_accepts_defective_share": len(crc_bad) / len(bad) if bad else None,
        "per_defect": {d: {"n": per[d], "checksum_only_accepts": per_crc[d]} for d in sorted(per)},
        "note": "synthetic codes; structural validity is not payee authenticity",
    }
    write_json(RESULTS / "payment_branch.json", res)
    log.info(
        f"payment branch: accepts {acc_valid}/{len(valid)} valid, "
        f"{len(acc_bad)}/{len(bad)} defective"
    )
    log.info(
        f"checksum-only: accepts {len(crc_bad)}/{len(bad)} defective "
        f"({100 * len(crc_bad) / max(1, len(bad)):.0f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
