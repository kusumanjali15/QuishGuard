"""Latency and memory of ``scan()`` on this machine (single URL at a time, CPU).

    python scripts/benchmark.py [--n 300 --repeats 5]

Uses ``--n`` URLs from the Mendeley holdout (or the dataset) after a warm-up.
Run with the laptop on mains power and nothing else running. Reports median and
95th percentile per scan, model size, and process memory (if ``psutil`` is installed).
Writes ``data/results/benchmark.json``. Numbers are for this machine, not a phone.
"""

from __future__ import annotations

import argparse
import platform
import time

import numpy as np
from common import RESULTS, load_dataset, make_logger, write_json

from quishguard.model.shipped import MODEL_DIR, MODEL_FILE
from quishguard.scan import Scanner

log = make_logger("bench")


def rss_mb() -> float | None:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / 1e6)
    except ImportError:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args(argv)
    df = load_dataset()
    m = df[df["source"] == "mendeley"]
    urls = (m if len(m) >= a.n else df).sample(a.n, random_state=0)["raw_url"].astype(str).tolist()
    mem0 = rss_mb()
    sc = Scanner(deadline_ms=10_000)
    t = time.perf_counter()
    sc.load()
    load_ms = (time.perf_counter() - t) * 1000
    for u in urls[:20]:
        sc.scan(u)
    times = []
    for _ in range(a.repeats):
        for u in urls:
            t = time.perf_counter()
            sc.scan(u)
            times.append((time.perf_counter() - t) * 1000)
    arr = np.asarray(times)
    res = {
        "scans": len(arr),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.quantile(arr, 0.95)),
        "model_load_ms": load_ms,
        "model_mb": (MODEL_DIR / MODEL_FILE).stat().st_size / 1e6,
        "rss_mb_before_load": mem0,
        "rss_mb_after": rss_mb(),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
    }
    write_json(RESULTS / "benchmark.json", res)
    log.info(
        f"median {res['median_ms']:.2f} ms, p95 {res['p95_ms']:.2f} ms, "
        f"model {res['model_mb']:.2f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
