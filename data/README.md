# Data (not committed)

Everything under `data/` except this file and `SOURCES.md` is git-ignored.

## `data/raw/`: one CSV per source, columns `url,label` (1 = phishing, 0 = legitimate)

| File | How to get it |
|---|---|
| `phishtank.csv`, `openphish.csv`, `phiusiil.csv`, `tranco.csv` | `python scripts/fetch_open_data.py` |
| `mendeley.csv` | Download the Mendeley Data phishing/legitimate URL dataset you used before, and save it with columns `url,label`. Its path-bearing rows are the **holdout** and are never used for the strict numbers. |
| `commoncrawl.csv` | `python scripts/sample_commoncrawl.py --crawl CC-MAIN-YYYY-WW` (queries only the Common Crawl index, not websites) |

## `data/manual/`: hand-made sets

| File | Columns | Notes |
|---|---|---|
| `tw_scam.csv` | `url[,source]` | Taiwan scam links (165 Anti-Fraud / TWNIC open data). Phishing only. |
| `tw_login_verified.csv` | `url[,institution_type]` | Hand-verified legitimate Taiwanese login pages (96 in the paper). |
| `allowlist.csv` | `domain,category,name` | Registered domains you have verified as official (bank, government, payment). Used by `scan`. |

## Generated

- `data/open/urls_labeled.csv`: built by `scripts/build_dataset.py`
- `data/results/`: scores, metrics and benchmarks from the training and evaluation scripts
