"""Blocking strategies and evaluation helpers for entity resolution."""

from collections import defaultdict
from itertools import combinations
import time

import pandas as pd


def exact_block_pairs(
    keys: pd.Series, max_block_size: int | None = None
) -> tuple[set[tuple[str, str]], dict[str, int]]:
    """Generate unique undirected pairs for records sharing a non-null exact key."""
    valid = keys.dropna()
    valid = valid[valid != ""]

    pairs: set[tuple[str, str]] = set()
    block_sizes: list[int] = []
    skipped_blocks = 0

    for _, idx in valid.groupby(valid).groups.items():
        size = len(idx)
        block_sizes.append(size)
        if size < 2:
            continue
        if max_block_size is not None and size > max_block_size:
            skipped_blocks += 1
            continue
        for id_a, id_b in combinations(sorted(idx), 2):
            pairs.add((id_a, id_b))

    size_series = pd.Series(block_sizes, dtype="int64")
    stats = {
        "covered": int(len(valid)),
        "blocks": int(len(block_sizes)),
        "skipped_blocks": skipped_blocks,
        "max_blk": int(size_series.max()) if len(size_series) else 0,
        "p95_blk": float(size_series.quantile(0.95)) if len(size_series) else 0.0,
    }
    return pairs, stats


def sorted_neighbourhood_pairs(
    df: pd.DataFrame,
    sort_cols: list[str],
    window: int,
    primary_cols: list[str],
) -> tuple[set[tuple[str, str]], dict[str, int]]:
    """Generate unique undirected pairs within a sliding window after sorting.

    Window definition: row i pairs with rows i+1 ... i+window-1.
    Rows missing any primary column are excluded to avoid NaN stacking.
    """
    if window < 2:
        raise ValueError("window must be >= 2")

    valid = df.loc[df[primary_cols].notna().all(axis=1), sort_cols].copy()
    for col in sort_cols:
        valid[col] = valid[col].fillna("").astype(str)

    valid["_rec_id"] = valid.index.astype(str)
    valid = valid.sort_values(sort_cols + ["_rec_id"], kind="mergesort")
    ids = valid.index.tolist()

    pairs: set[tuple[str, str]] = set()
    n = len(ids)
    for i in range(n):
        id_a = ids[i]
        end = min(i + window, n)
        for j in range(i + 1, end):
            id_b = ids[j]
            pairs.add((id_a, id_b) if id_a < id_b else (id_b, id_a))

    return pairs, {"covered": n, "window": window}


def _extract_trigrams(text: str, split_words: bool, n: int = 3) -> set[str]:
    """Extract unique character n-grams (within words when split_words=True)."""
    tokens = text.split() if split_words else [text]
    grams: set[str] = set()
    for tok in tokens:
        if len(tok) >= n:
            for i in range(len(tok) - n + 1):
                grams.add(tok[i : i + n])
    return grams


def char_trigram_pairs(
    series: pd.Series,
    max_block_size: int,
    split_words: bool = False,
    n: int = 3,
    min_shared: int = 1,
) -> tuple[set[tuple[str, str]], dict[str, object]]:
    """Generate pairs sharing >= min_shared trigrams, skipping overly frequent grams."""
    if min_shared < 1:
        raise ValueError("min_shared must be >= 1")

    index_map: dict[str, list[str]] = defaultdict(list)
    covered = 0

    for rec_id, val in series.items():
        if pd.isna(val):
            continue
        text = str(val)
        grams = _extract_trigrams(text, split_words=split_words, n=n)
        if not grams:
            continue
        covered += 1
        for g in grams:
            index_map[g].append(rec_id)

    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    kept_grams = 0
    skipped: list[tuple[str, int]] = []
    max_kept_blk = 0
    raw_pair_hits = 0

    for gram, rec_ids in index_map.items():
        size = len(rec_ids)
        if size < 2:
            continue
        if size > max_block_size:
            skipped.append((gram, size))
            continue
        kept_grams += 1
        if size > max_kept_blk:
            max_kept_blk = size
        for id_a, id_b in combinations(sorted(rec_ids), 2):
            raw_pair_hits += 1
            pair_counts[(id_a, id_b)] += 1

    pairs = {p for p, cnt in pair_counts.items() if cnt >= min_shared}
    skipped.sort(key=lambda item: item[1], reverse=True)
    stats: dict[str, object] = {
        "covered": covered,
        "df_cap_pct": round(100.0 * max_block_size / len(series), 2),
        "kept_grams": kept_grams,
        "skipped_grams": len(skipped),
        "max_kept_blk": max_kept_blk,
        "raw_pair_hits": raw_pair_hits,
        "top_skipped": skipped[:5],
    }
    return pairs, stats


def evaluate_pairs(
    pairs: set[tuple[str, str]], meta: pd.DataFrame
) -> dict[str, float | int]:
    """Compute blocking gate metrics using undirected pairs."""
    n_records = len(meta)
    possible_pairs = n_records * (n_records - 1) // 2
    total_true = int(
        meta.groupby("entity_id").size().apply(lambda k: k * (k - 1) // 2).sum()
    )

    entity_map = meta["entity_id"].to_dict()
    true_found = sum(1 for a, b in pairs if entity_map[a] == entity_map[b])
    candidates = len(pairs)

    return {
        "candidates": candidates,
        "pairs_per_rec": round(candidates / n_records, 2),
        "true_found": true_found,
        "pc_pct": round(100.0 * true_found / total_true, 2) if total_true else 0.0,
        "pq_pct": round(100.0 * true_found / candidates, 2) if candidates else 0.0,
        "rr_pct": round(100.0 * (1.0 - candidates / possible_pairs), 4)
        if possible_pairs
        else 0.0,
    }


EXACT_NO_ID_COLS = ["dob_norm", "name_sorted", "postcode_norm"]
SN_CONFIGS = [
    (["name_sorted", "dob_norm", "postcode_norm"], ["name_sorted"]),
    (["dob_norm", "name_sorted", "postcode_norm"], ["dob_norm"]),
    (
        ["postcode_norm", "address_1_compact", "dob_norm", "name_sorted"],
        ["postcode_norm", "address_1_compact"],
    ),
]


def build_candidate_pairs(
    df: pd.DataFrame,
    strategy: str,
    tri_cap: int = 20,
    sn_window: int = 5,
    min_shared_tri: int = 2,
) -> set[tuple[str, str]]:
    """Single source of truth for locked blocking strategies."""
    pairs: set[tuple[str, str]] = set()

    if strategy in {"exact_no_id", "exact_with_id", "exact_no_id+tri2", "exact_with_id+tri2"}:
        cols = EXACT_NO_ID_COLS.copy()
        if "with_id" in strategy:
            cols.append("soc_sec_id_norm")
        for col in cols:
            pset, _ = exact_block_pairs(df[col])
            pairs |= pset

    if strategy in {"sn_w5", "sn_w5+tri2"}:
        for sort_cols, primary_cols in SN_CONFIGS:
            pset, _ = sorted_neighbourhood_pairs(df, sort_cols, sn_window, primary_cols)
            pairs |= pset

    if strategy.endswith("+tri2"):
        p_name, _ = char_trigram_pairs(
            df["name_sorted"], max_block_size=tri_cap, split_words=True, min_shared=min_shared_tri
        )
        p_addr, _ = char_trigram_pairs(
            df["address_1_compact"], max_block_size=tri_cap, split_words=False, min_shared=min_shared_tri
        )
        pairs |= p_name | p_addr

    valid_strategies = {
        "exact_no_id",
        "exact_with_id",
        "sn_w5",
        "exact_no_id+tri2",
        "exact_with_id+tri2",
        "sn_w5+tri2",
    }
    if strategy not in valid_strategies:
        raise ValueError(f"Unknown strategy: {strategy}")

    return pairs


if __name__ == "__main__":
    from src.clean import clean_records
    from src.load_data import load_dataset_with_splits

    raw_df, meta = load_dataset_with_splits()
    train_mask = meta["split"] == "train"
    val_mask = meta["split"] == "val"

    train_clean = clean_records(raw_df.loc[train_mask])
    train_meta = meta.loc[train_mask]
    val_clean = clean_records(raw_df.loc[val_mask])
    val_meta = meta.loc[val_mask]

    # Same ~0.67% DF cap scaled from train (20/3001) to val (1001)
    train_df_frac = 20 / len(train_clean)
    val_scaled_cap = max(2, round(train_df_frac * len(val_clean)))

    runs = [
        ("train", train_clean, train_meta, "exact_no_id", 20),
        ("train", train_clean, train_meta, "sn_w5", 20),
        ("train", train_clean, train_meta, "exact_no_id+tri2", 20),
        ("train", train_clean, train_meta, "exact_with_id+tri2", 20),
        ("train", train_clean, train_meta, "sn_w5+tri2", 20),
        ("val", val_clean, val_meta, "exact_no_id", 20),
        ("val", val_clean, val_meta, "sn_w5", 20),
        ("val", val_clean, val_meta, "exact_no_id+tri2", 20),
        ("val", val_clean, val_meta, "exact_no_id+tri2", val_scaled_cap),
        ("val", val_clean, val_meta, "exact_with_id+tri2", 20),
        ("val", val_clean, val_meta, "sn_w5+tri2", 20),
        ("val", val_clean, val_meta, "sn_w5+tri2", val_scaled_cap),
    ]

    rows = []
    train_winner_pairs: set[tuple[str, str]] = set()
    for split_name, df_s, meta_s, strat, cap in runs:
        t0 = time.perf_counter()
        pset = build_candidate_pairs(df_s, strat, tri_cap=cap)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        if split_name == "train" and strat == "exact_no_id+tri2":
            train_winner_pairs = pset
        cap_label = f"c{cap}" if strat.endswith("+tri2") else "-"
        rows.append(
            {
                "split": split_name,
                "strategy": strat,
                "tri_cap": cap_label,
                **evaluate_pairs(pset, meta_s),
                "ms": ms,
            }
        )

    print(f"Blocking Gate Confirmation (test untouched | val scaled cap={val_scaled_cap} for ~{train_df_frac*100:.2f}% DF)\n")
    print(pd.DataFrame(rows).to_string(index=False))

    # Inspect the true pairs still missed by exact_no_id+tri2 (cap=20) on train
    missed: list[tuple[str, str]] = []
    for _, grp in train_meta.groupby("entity_id"):
        ids = sorted(grp.index.tolist())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                p = (ids[i], ids[j])
                if p not in train_winner_pairs:
                    missed.append(p)

    print(f"\nMissed by exact_no_id+tri2_c20 on train: {len(missed)}")
    show_cols = ["given_name_norm", "surname_norm", "dob_norm", "postcode_norm", "address_1_compact", "soc_sec_id_norm"]
    for a, b in missed:
        print(f"  {a}: {train_clean.loc[a, show_cols].to_dict()}")
        print(f"  {b}: {train_clean.loc[b, show_cols].to_dict()}")
        print()