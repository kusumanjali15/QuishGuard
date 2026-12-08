# QuishGuard

Offline QR-code phishing ("quishing") detection for banking and payment apps.

QuishGuard takes the text decoded from a QR code and returns a verdict, without any
network call on the scan path. Layers run cheapest first, and the first layer that
can decide, decides:

```
QR payload ─► Tier 0 router (rules) ─┬─► payment branch: EMVCo fields + CRC + Taiwan policy ─► PAYMENT_PARSED / MALFORMED
                                     ├─► shortened link (not expanded offline)               ─► SUSPICIOUS
                                     ├─► allowlist of confirmed institutions                  ─► SAFE
                                     └─► Tier 1 lexical model (28 URL features, LightGBM)    ─► SAFE / SUSPICIOUS / MALICIOUS
                                         (optional Tier 2 multilingual MiniLM encoder: evaluated, not adopted)
```

**A failure, timeout or missing model never returns `SAFE`** (it returns `UNAVAILABLE`).
A structurally valid payment code is reported as `PAYMENT_PARSED`, never `SAFE`: a
well-formed code can still carry an attacker's account.

Paper: *QuishGuard: A Resource-Aware Architecture and Strict Evaluation of Network-Free
QR-Code Phishing Detection for Payment Apps*. Kusumanjali Vegi, Akshat Gaurav,
Kwok Tai Chui, Brij B. Gupta (ISEP Paris; CCRI, Asia University; Hong Kong
Metropolitan University). Supported by the Taiwan Experience Education Program (TEEP).

> **Rebuilt repository.** The original working copy was lost before it was pushed.
> This version was rebuilt in December 2026 from the project's design records; see
> [`docs/RECOVERY.md`](docs/RECOVERY.md) for what was restored exactly and what was
> rewritten. The datasets and the trained model must be regenerated, so numbers from
> a fresh run will differ somewhat from those in the paper.

## Use

```python
from quishguard import scan

r = scan("http://secure-login-verify.example/account/update?id=1")
r.status     # ScanStatus.SAFE / SUSPICIOUS / MALICIOUS / PAYMENT_PARSED / MALFORMED / NON_URL_PAYLOAD / UNAVAILABLE
r.layer      # which layer decided: router / payment / allowlist / model / input / error
r.reasons    # human-readable reasons
r.payment    # parsed EMVCo fields and defects, for payment codes
```

`scan` never raises. For an app, create one `Scanner`, call `Scanner.load()` at start-up
and `Scanner.unload()` to release memory.

### Host non-intrusion requirements

| | Requirement | How |
|---|---|---|
| R1 | Interface isolation | `scan` never raises; every exception becomes `UNAVAILABLE` |
| R2 | Idle silence | no threads, timers or background work |
| R3 | Bounded, reclaimable memory | model loads on first use; `unload()` frees it |
| R4 | Bounded response | over `deadline_ms` (default 250 ms) returns `UNAVAILABLE` |
| R5 | No network on the scan path | offline public-suffix snapshot, local model, no link expansion |

## Set up (Windows, from `C:\dev\QuishGuard`)

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e ".[train,decode,dev]"
.venv\Scripts\python -m pytest -q
```

## Rebuild the data and the model

1. **Download the automatic sources** (PhishTank, OpenPhish, PhiUSIIL, Tranco):
   `.venv\Scripts\python scripts\fetch_open_data.py`
2. **Add the manual sources** described in [`data/README.md`](data/README.md): the
   Mendeley holdout, Common Crawl pages (`scripts\sample_commoncrawl.py`), the Taiwan
   scam and login sets, and your verified allowlist (`data\manual\allowlist.csv`).
3. **Build the dataset:** `.venv\Scripts\python scripts\build_dataset.py`
4. **Train and ship L0:** `.venv\Scripts\python scripts\train_l0.py`
   (add `--tune 20` for the light hyper-parameter search). Writes
   `quishguard\models\l0_model.txt` and `model_card.json`.
5. **Evaluate:** `scripts\evaluate.py`, `scripts\evaluate_payment_branch.py`,
   `scripts\benchmark.py` → `docs\results.md` and `data\results\`.
6. **Optional Tier-2 experiment:** `pip install -e ".[tier2]"`, then
   `scripts\tier2_experiment.py embed` and `... run`.
7. **Demo:** `.venv\Scripts\python examples\demo.py`

Commit the model files in `quishguard/models/` after training; never commit `data/`.

## Evaluation protocol (why the strict numbers are lower than published ones)

- **Domain-grouped splits:** every URL of a registered domain is on one side of every
  split, so the model gets no credit for recognising a website it has seen.
- **No shortcut features:** the TLD and format traits (`https://`, `www.`, trailing
  slash, port) mostly identify which dataset a URL came from; they are kept out of the
  model and used only in an ablation.
- **Per-stratum thresholds:** path-bearing and bare URLs get their own thresholds,
  set on out-of-fold legitimate scores (1% FPR → `SUSPICIOUS`, 0.1% → `MALICIOUS`).
- **Independent tests:** a source-disjoint Mendeley holdout, leave-Common-Crawl-out,
  Taiwan scam links and 96 hand-verified Taiwanese login pages.
- `scripts/evaluate.py` also reports the conventional random-split protocol, clearly
  labelled as not strict, for comparison with published work.

## Repository layout

```
quishguard/            the SDK
  scan.py              scan() and Scanner (layer order, R1-R5)
  router.py            Tier 0 payload router
  twqr/                EMVCo TLV + CRC, payment checks, synthetic test codes
  allowlist.py         strict registered-domain allowlist (lookalike-safe)
  features/            URL normalisation and the 28 lexical features
  model/               training recipe (stage1.py) and shipped-model loader
  cascade/             Tier-2 encoder / fusion / cascade (experiment, not used by scan)
  models/              trained model + model card (after training)
scripts/               data, training, evaluation, benchmark, Tier-2 experiment
tests/                 pytest suite (no data or network needed)
docs/                  architecture, recovery notes, generated results
examples/demo.py       QR image → decode → scan
```

## Limitations

- Nothing has been measured on a phone yet; latency figures are laptop CPU.
- Payment tests use synthetic codes; the branch checks validity, not payee authenticity.
- Lexical features carry little signal for bare domains; most Taiwan scam links are bare.

## Data and licences

Training sources have different terms (OpenPhish's community feed is non-commercial,
for example). Record the terms you accept in `data/SOURCES.md` and check them before
any commercial use of a trained model. No licence is granted for this code unless a
`LICENSE` file is added.
