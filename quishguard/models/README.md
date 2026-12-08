# Shipped model

`scripts/train_l0.py` writes two files here:

- `l0_model.txt`: the Tier-1 LightGBM booster (text format, a few MB);
- `model_card.json`: feature-spec tag, per-stratum thresholds, calibration, the booster's
  SHA-256 and a training summary.

`scan()` refuses to load a booster whose hash or feature tag does not match the card,
and then returns `UNAVAILABLE` instead of a verdict. Until a model is trained, link
scans return `UNAVAILABLE`; the router, payment branch and allowlist still work.
