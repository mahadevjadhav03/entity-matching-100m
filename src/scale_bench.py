"""Synthetic 10k / 100k / 1M stage-wise scale & skew benchmark.

Pair counts are computed analytically from block-size histograms so giant hot
blocks never materialize in RAM. Synthetic cardinalities and Zipf exponents
are explicit assumptions, not measurements from a real 100M dataset.
"""

import ctypes
from ctypes import wintypes
import gc
from pathlib import Path
import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.blocking import build_candidate_pairs
from src.clean import clean_records
from src.cluster_eval import connected_components
from src.features import build_pair_features
from src.load_data import load_dataset_with_splits

SCALES = (10_000, 100_000, 1_000_000)
N_GIVEN = 2_000
N_SURNAMES = 20_000
N_POSTCODES = 1_000
N_DOBS = 36_525  # 100 years (1900-1999)
SENTINEL_DOB_FRAC = 0.02

CAP_ABS = 500
SN_WINDOW = 5
MAX_MAT_PAIRS = 500_000
MAX_RAM_MB = 8_192.0
SEED = 42


def get_process_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, cumulative_peak_rss_mb) on Windows, else (nan, nan)."""
    try:

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            mib = 1024.0**2
            return round(pmc.WorkingSetSize / mib, 1), round(
                pmc.PeakWorkingSetSize / mib, 1
            )
    except Exception:
        pass
    return float("nan"), float("nan")


def _zipf_ids(
    rng: np.random.Generator, n: int, card: int, exp: float
) -> np.ndarray:
    ranks = np.arange(1, card + 1, dtype=np.float64)
    weights = 1.0 / (ranks**exp)
    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    return np.minimum(np.searchsorted(cdf, rng.random(n)), card - 1).astype(np.int32)


def _generate_keys(
    n: int, dist: str, rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], float]:
    t0 = time.perf_counter()
    if dist == "uniform":
        given = rng.integers(0, N_GIVEN, size=n, dtype=np.int32)
        surname = rng.integers(0, N_SURNAMES, size=n, dtype=np.int32)
        postcode = rng.integers(0, N_POSTCODES, size=n, dtype=np.int32)
        dob = rng.integers(0, N_DOBS, size=n, dtype=np.int32)
    elif dist == "skewed":
        given = _zipf_ids(rng, n, N_GIVEN, exp=0.85)
        surname = _zipf_ids(rng, n, N_SURNAMES, exp=0.80)
        postcode = _zipf_ids(rng, n, N_POSTCODES, exp=0.70)
        dob = rng.integers(0, N_DOBS, size=n, dtype=np.int32)
        dob[rng.random(n) < SENTINEL_DOB_FRAC] = 0  # Sentinel e.g. 19000101
    else:
        raise ValueError(f"Unknown dist: {dist}")

    keys = {
        "surname": surname,
        "postcode": postcode,
        "dob": dob,
        "given+surname": given.astype(np.int64) * 100_000 + surname,
        "surname+postcode": surname.astype(np.int64) * 10_000 + postcode,
        "surname+dob": surname.astype(np.int64) * 100_000 + dob,
    }
    gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return keys, gen_ms


def _top1_pct(arr: np.ndarray) -> float:
    _, counts = np.unique(arr, return_counts=True)
    return round(100.0 * int(counts.max()) / len(arr), 2)


def _block_stats(arr: np.ndarray, n: int) -> dict[str, object]:
    tracemalloc.start()
    t0 = time.perf_counter()
    _, counts = np.unique(arr, return_counts=True)
    blk_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_mb, peak_rss_mb = get_process_memory_mb()
    c64 = counts.astype(np.int64)
    total_pairs = int((c64 * (c64 - 1) // 2).sum())
    over = c64 > CAP_ABS
    dropped_pct = round(100.0 * int(c64[over].sum()) / n, 2)

    flags: list[str] = []
    if not np.isnan(rss_mb) and rss_mb > MAX_RAM_MB:
        flags.append("STOP_RAM_LIMIT")
    if total_pairs > MAX_MAT_PAIRS:
        flags.append("STOP_PAIR_BUDGET")
    if dropped_pct >= 5.0:
        flags.append("WARN_CAP500_DROP")

    return {
        "blk_ms": blk_ms,
        "max_blk": int(c64.max()),
        "pairs": total_pairs,
        "p_per_rec": round(total_pairs / n, 2),
        "cap500_drop%": dropped_pct,
        "sn_ovf%": np.nan,
        "py_peak_mb": round(peak_bytes / (1024**2), 2),
        "rss_mb": rss_mb,
        "peak_mb": peak_rss_mb,
        "status": "|".join(flags) if flags else "OK",
    }


def _sn_stats(
    primary: np.ndarray, tiebreak: np.ndarray, n: int
) -> dict[str, object]:
    tracemalloc.start()
    t0 = time.perf_counter()
    order = np.lexsort((tiebreak, primary))
    blk_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del order

    _, counts = np.unique(primary, return_counts=True)
    ovf_pct = round(100.0 * int(counts[counts > SN_WINDOW].sum()) / n, 2)
    sn_pairs = int((SN_WINDOW - 1) * n - SN_WINDOW * (SN_WINDOW - 1) // 2)
    rss_mb, peak_rss_mb = get_process_memory_mb()

    flags: list[str] = []
    if not np.isnan(rss_mb) and rss_mb > MAX_RAM_MB:
        flags.append("STOP_RAM_LIMIT")
    if sn_pairs > MAX_MAT_PAIRS:
        flags.append("STOP_PAIR_BUDGET")
    if ovf_pct >= 5.0:
        flags.append("WARN_SN_OVF")

    return {
        "blk_ms": blk_ms,
        "max_blk": int(counts.max()),
        "pairs": sn_pairs,
        "p_per_rec": round(sn_pairs / n, 2),
        "cap500_drop%": np.nan,
        "sn_ovf%": ovf_pct,
        "py_peak_mb": round(peak_bytes / (1024**2), 2),
        "rss_mb": rss_mb,
        "peak_mb": peak_rss_mb,
        "status": "|".join(flags) if flags else "OK",
    }


def benchmark_downstream_stages() -> tuple[pd.DataFrame, dict[str, float]]:
    """Measure real cleaning, feature extraction, model scoring, and clustering stages."""
    rows: list[dict[str, object]] = []
    rates: dict[str, float] = {}

    # 1. Clean + Blocking + Pair Features on Febrl3 train split (test stays untouched)
    raw_df, meta = load_dataset_with_splits()
    train_raw = raw_df.loc[meta["split"] == "train"]

    tracemalloc.start()
    t0 = time.perf_counter()
    train_clean = clean_records(train_raw)
    clean_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_mb, _ = get_process_memory_mb()
    rows.append(
        {
            "stage": "clean_records",
            "input": f"{len(train_raw):,} recs",
            "time_ms": round(clean_ms, 1),
            "rate_per_s": round(len(train_raw) / (clean_ms / 1000.0)),
            "py_peak_mb": round(peak_b / (1024**2), 2),
            "rss_mb": rss_mb,
            "status": "OK",
        }
    )

    pairs = build_candidate_pairs(train_clean, "exact_no_id+tri2", tri_cap=20)
    tracemalloc.start()
    t0 = time.perf_counter()
    _ = build_pair_features(train_clean, pairs, meta=None)
    feat_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    feat_rate = len(pairs) / (feat_ms / 1000.0)
    rates["feat_pairs_per_s"] = feat_rate
    rss_mb, _ = get_process_memory_mb()
    rows.append(
        {
            "stage": "build_pair_features",
            "input": f"{len(pairs):,} pairs",
            "time_ms": round(feat_ms, 1),
            "rate_per_s": round(feat_rate),
            "py_peak_mb": round(peak_b / (1024**2), 2),
            "rss_mb": rss_mb,
            "status": "OK",
        }
    )

    # 2. LogReg predict_proba throughput on 100k x 19 float64
    rng = np.random.default_rng(SEED)
    clf = LogisticRegression(max_iter=200).fit(
        rng.normal(size=(5_000, 19)), rng.integers(0, 2, size=5_000)
    )
    X_eval = rng.normal(size=(100_000, 19))
    _ = clf.predict_proba(X_eval[:1_000])
    tracemalloc.start()
    t0 = time.perf_counter()
    _ = clf.predict_proba(X_eval)
    mod_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mod_rate = 100_000 / (mod_ms / 1000.0)
    rates["model_pairs_per_s"] = mod_rate
    rss_mb, _ = get_process_memory_mb()
    rows.append(
        {
            "stage": "logreg_predict_proba",
            "input": "100,000 x 19",
            "time_ms": round(mod_ms, 1),
            "rate_per_s": round(mod_rate),
            "py_peak_mb": round(peak_b / (1024**2), 2),
            "rss_mb": rss_mb,
            "status": "OK",
        }
    )
    del X_eval
    gc.collect()

    # 3. Union-Find connected components scaling (10k, 100k, 500k edges)
    for m_edges in (10_000, 100_000, 500_000):
        rss_pre, _ = get_process_memory_mb()
        if not np.isnan(rss_pre) and rss_pre > MAX_RAM_MB:
            rows.append(
                {
                    "stage": "union_find",
                    "input": f"{m_edges:,} edges",
                    "time_ms": np.nan,
                    "rate_per_s": np.nan,
                    "py_peak_mb": np.nan,
                    "rss_mb": rss_pre,
                    "status": "STOP_RAM_LIMIT",
                }
            )
            break
        try:
            n_nodes = max(1_000, m_edges // 2)
            u = rng.integers(0, n_nodes, size=m_edges, dtype=np.int32)
            v = rng.integers(0, n_nodes, size=m_edges, dtype=np.int32)
            edges = [(f"r{a}", f"r{b}") for a, b in zip(u.tolist(), v.tolist())]
            tracemalloc.start()
            t0 = time.perf_counter()
            comps = connected_components(edges)
            uf_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss_mb, _ = get_process_memory_mb()
            rows.append(
                {
                    "stage": "union_find",
                    "input": f"{m_edges:,} edges ({len(comps):,} grps)",
                    "time_ms": round(uf_ms, 1),
                    "rate_per_s": round(m_edges / (uf_ms / 1000.0)),
                    "py_peak_mb": round(peak_b / (1024**2), 2),
                    "rss_mb": rss_mb,
                    "status": "OK",
                }
            )
            del edges, comps, u, v
            gc.collect()
        except MemoryError:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            rss_mb, _ = get_process_memory_mb()
            rows.append(
                {
                    "stage": "union_find",
                    "input": f"{m_edges:,} edges",
                    "time_ms": np.nan,
                    "rate_per_s": np.nan,
                    "py_peak_mb": np.nan,
                    "rss_mb": rss_mb,
                    "status": "STOP_MEM_ERR",
                }
            )
            break

    return pd.DataFrame(rows), rates


def main() -> None:
    rng = np.random.default_rng(SEED)
    blk_rows: list[dict[str, object]] = []
    skew_notes: list[str] = []

    stop_all = False
    for n in SCALES:
        if stop_all:
            break
        for dist in ("uniform", "skewed"):
            rss_pre, _ = get_process_memory_mb()
            if not np.isnan(rss_pre) and rss_pre > MAX_RAM_MB:
                blk_rows.append(
                    {
                        "n": n,
                        "dist": dist,
                        "strategy": "ALL",
                        "gen_ms": np.nan,
                        "blk_ms": np.nan,
                        "max_blk": np.nan,
                        "pairs": np.nan,
                        "p_per_rec": np.nan,
                        "cap500_drop%": np.nan,
                        "sn_ovf%": np.nan,
                        "py_peak_mb": np.nan,
                        "rss_mb": rss_pre,
                        "peak_mb": get_process_memory_mb()[1],
                        "status": "STOP_RAM_LIMIT",
                    }
                )
                stop_all = True
                break
            try:
                keys, gen_ms = _generate_keys(n, dist, rng)
            except MemoryError:
                blk_rows.append(
                    {
                        "n": n,
                        "dist": dist,
                        "strategy": "DATA_GEN",
                        "gen_ms": np.nan,
                        "blk_ms": np.nan,
                        "max_blk": np.nan,
                        "pairs": np.nan,
                        "p_per_rec": np.nan,
                        "cap500_drop%": np.nan,
                        "sn_ovf%": np.nan,
                        "py_peak_mb": np.nan,
                        "rss_mb": get_process_memory_mb()[0],
                        "peak_mb": get_process_memory_mb()[1],
                        "status": "STOP_MEM_ERR",
                    }
                )
                stop_all = True
                break

            if dist == "skewed" and n == 1_000_000:
                skew_notes.append(
                    f"1M skewed top-1 shares: surname={_top1_pct(keys['surname'])}%, "
                    f"given+surname={_top1_pct(keys['given+surname'])}%, "
                    f"postcode={_top1_pct(keys['postcode'])}%, "
                    f"dob(sentinel)={_top1_pct(keys['dob'])}%"
                )

            for key_name in (
                "surname",
                "postcode",
                "dob",
                "given+surname",
                "surname+postcode",
                "surname+dob",
            ):
                stats = _block_stats(keys[key_name], n)
                blk_rows.append(
                    {
                        "n": n,
                        "dist": dist,
                        "strategy": f"exact:{key_name}",
                        "gen_ms": gen_ms,
                        **stats,
                    }
                )

            for label, prim, tie in (
                (f"sn:surname_w{SN_WINDOW}", keys["surname"], keys["dob"]),
                (f"sn:sur+pc_w{SN_WINDOW}", keys["surname+postcode"], keys["dob"]),
            ):
                stats = _sn_stats(prim, tie, n)
                blk_rows.append(
                    {"n": n, "dist": dist, "strategy": label, "gen_ms": gen_ms, **stats}
                )

            del keys
            gc.collect()

    blk_df = pd.DataFrame(blk_rows)
    stage_df, rates = benchmark_downstream_stages()

    # Build projected downstream time & min int32 pair-array floor table
    focus = blk_df[
        blk_df["strategy"].isin(
            (
                "exact:surname",
                "exact:given+surname",
                "exact:surname+postcode",
                "exact:surname+dob",
                f"sn:sur+pc_w{SN_WINDOW}",
            )
        )
    ].copy()
    focus["est_int32_mb"] = (focus["pairs"] * 8 / (1024**2)).round(1)
    focus["est_feat_s"] = (focus["pairs"] / rates["feat_pairs_per_s"]).round(1)
    focus["est_model_s"] = (focus["pairs"] / rates["model_pairs_per_s"]).round(2)
    proj_cols = [
        "n",
        "dist",
        "strategy",
        "max_blk",
        "pairs",
        "est_int32_mb",
        "est_feat_s",
        "est_model_s",
        "status",
    ]
    proj_df = focus[proj_cols]

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)

    print("Synthetic Assumptions (NOT real 100M measurements):")
    print(
        f"  given={N_GIVEN:,} (skew exp=0.85), surname={N_SURNAMES:,} (skew exp=0.80), "
        f"postcode={N_POSTCODES:,} (skew exp=0.70), dob={N_DOBS:,} (sentinel={SENTINEL_DOB_FRAC*100:.0f}%)"
    )
    print(
        f"  Guardrails: abs_cap={CAP_ABS}, sn_w={SN_WINDOW}, "
        f"max_mat_pairs={MAX_MAT_PAIRS:,}, max_ram_mb={MAX_RAM_MB:,.0f}"
    )
    for note in skew_notes:
        print(f"  {note}")

    print("\n=== TABLE 1: Blocking Stage (10k / 100k / 1M, uniform vs skewed) ===")
    print(blk_df.to_string(index=False))

    print("\n=== TABLE 2: Measured Downstream Stages (real code, single-threaded) ===")
    print(stage_df.to_string(index=False))

    print(
        "\n=== TABLE 3: Projected Downstream Cost & Stop Points "
        "(linear extrapolation; est_int32_mb = 8 B/pair floor only) ==="
    )
    print(proj_df.to_string(index=False))

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    blk_df.to_csv(out_dir / "scale_blocking.csv", index=False)
    stage_df.to_csv(out_dir / "scale_stages.csv", index=False)
    proj_df.to_csv(out_dir / "scale_projected.csv", index=False)
    print(f"\nSaved CSVs to {out_dir}\\scale_blocking.csv, scale_stages.csv, scale_projected.csv")


if __name__ == "__main__":
    main()