# Recovery notes (December 2026)

The original `C:\dev\QuishGuard` working copy was deleted in late November 2026,
before any commit had been pushed to GitHub. This repository was rebuilt from the
project's written records: the build prompts, design specifications and session
transcripts used during development.

## Restored exactly

These files were written in full during the Tier-2 work and replayed from the
transcripts, including every later patch:

- `quishguard/cascade/__init__.py`, `encoder.py`, `fusion.py`, `cascade.py`
- `tests/test_cascade.py` (74 tests; all pass against the rebuilt core)

The only change is formatting with `ruff format`.

## Rewritten from the design

Each item below was rewritten to the documented specification and to the
interfaces the restored cascade code imports (`normalize_url`, `MAIN_FEATURES`,
`main_features`, `feature_spec_tag`, `ScanStatus`):

| Area | Specification it follows |
|---|---|
| `features/normalize.py` | scheme, `www.`, port, fragment and tracking parameters removed; format traits only for the ablation |
| `features/lexical.py` | the 28-feature main set (lengths, counts, ratios, flags, entropies, sensitive tokens, `has_path`, `has_query`); no TLD, no format traits |
| `router.py` | EMVCo / TWQRP / shortened URL / URL / non-URL / empty |
| `twqr/` | strict TLV parser, CRC-16/CCITT-FALSE, EMVCo structure checks, Taiwan policy (TWD 901, TW), synthetic valid and defective codes |
| `allowlist.py` | registered-domain match with the public suffix list; lookalike, userinfo and hosting-platform tests |
| `model/stage1.py` | domain-grouped folds, cap of 100 rows per (domain, label), equal class weight per `has_path` stratum, domain-grouped early stopping |
| `model/shipped.py`, `scan.py`, `result.py` | layer order, verdicts, fail-safe contract, R1-R5 |
| `scripts/` | fetch, build, train, evaluate, payment-branch test, benchmark, Tier-2 experiment |

The seven original `scripts/tier2/*` files depended on lost intermediate files and
modules (`final_phase.py`, `nn/runs/*.npz`, and others), so they were replaced by one
self-contained `scripts/tier2_experiment.py` that applies the same decision rule.

## Lost, and how to regenerate it

| Lost | Regenerate with |
|---|---|
| `urls_labeled.csv` and the per-source downloads | `scripts/fetch_open_data.py`, manual sources in `data/README.md`, `scripts/build_dataset.py` |
| Common Crawl samples (CC, CC2 login pages) | `scripts/sample_commoncrawl.py` (a fresh crawl ID gives different pages) |
| Taiwan scam set (165 / TWNIC) and the 96 verified login pages | re-export or re-verify into `data/manual/` |
| Verified allowlist (`tw_domains_confirmed.csv`) | re-verify into `data/manual/allowlist.csv` |
| Trained model, model card, all results | `scripts/train_l0.py`, `scripts/evaluate.py` |

Because the data are downloaded again and the code was rewritten, a fresh run will
not reproduce the paper's numbers exactly (for example ROC-AUC 0.863 or 36.9% recall
at 1% FPR). Report the new numbers from `docs/results.md`, and say which version of
the data they come from.

## First retraining run (December 2026): differences from the paper

The first model trained on the rebuilt repository is **not comparable** with the
numbers published in the paper (for example ROC-AUC 0.863 or 36.9% recall at 1% FPR).
Report its numbers as a new run, with these differences stated:

- **OpenPhish is missing.** Its `robots.txt` disallows our downloader, and the source
  was skipped instead of worked around. The phishing side is PhishTank + PhiUSIIL
  (plus Mendeley for the holdout).
- **No allowlist.** `data/manual/allowlist.csv` is empty, so Taiwanese bank and
  government links are scored by the model alone.
- **No hand-verified login pages.** The 96 Taiwanese login pages were lost and not
  re-verified, so there is no login false-alarm count.
- **Common Crawl is a new, clustered sample.** It comes from one crawl
  (`CC-MAIN-2026-47`) through the bulk index files, sampled by index block: each block
  holds alphabetically adjacent domains, so pages arrive in clusters of similar sites
  rather than spread evenly. About half the rows are `.tw` domains. Obvious error pages
  are removed (`error`, `404`, `notfound` or `aspxerrorpath` in the path or query; plain
  substring matching, so an ID containing `404` is removed as well).
- **The Taiwan test set is rebuilt.** The scam side is the NPA 165 list (data.gov.tw
  176455), which gives domain names only, so every scam row is a bare domain; domains
  that also appear in PhishTank, PhiUSIIL, the full Tranco list or Common Crawl are
  removed. The legitimate side is 20% of the `.tw` Common Crawl domains, held out of
  training (seeded, grouped by domain). Because the scam rows are bare and the
  legitimate rows have paths, the Taiwan AUC partly reflects path presence.
- The paper's other Taiwan scam sources (fake-investment and TWNIC lists) were not
  re-imported.
