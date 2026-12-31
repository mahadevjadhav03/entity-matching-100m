"""Minimal, lossless cleaning helpers for Febrl3 records."""

import re

import numpy as np
import pandas as pd

VALID_AU_STATES = {"nsw", "vic", "qld", "wa", "sa", "tas", "act", "nt"}
TEXT_COLS = ["given_name", "surname", "address_1", "address_2", "suburb"]
ID_COLS = ["street_number", "postcode", "soc_sec_id"]


def _normalize_text(series: pd.Series) -> pd.Series:
    """Lowercase and collapse whitespace while keeping missing values as NaN."""
    return series.map(
        lambda val: (" ".join(str(val).lower().split()) or np.nan)
        if pd.notna(val)
        else np.nan
    )


def _remove_spaces(series: pd.Series) -> pd.Series:
    """Remove spaces for secondary comparisons while preserving NaN."""
    return series.map(
        lambda val: str(val).replace(" ", "") if pd.notna(val) else np.nan
    )


def clean_records(df: pd.DataFrame) -> pd.DataFrame:
    """Add normalized columns and validity flags without modifying raw columns."""
    out = df.copy()

    for col in TEXT_COLS + ID_COLS:
        out[f"{col}_norm"] = _normalize_text(out[col])

    # Keep space-free versions strictly separate to preserve token boundaries
    out["address_1_compact"] = _remove_spaces(out["address_1_norm"])
    out["address_2_compact"] = _remove_spaces(out["address_2_norm"])

    # Keep typo text intact in state_norm; add explicit validity columns
    out["state_norm"] = _normalize_text(out["state"])
    out["state_valid_only"] = out["state_norm"].where(
        out["state_norm"].isin(VALID_AU_STATES), np.nan
    )
    out["state_is_invalid_typo"] = out["state_norm"].notna() & ~out["state_norm"].isin(
        VALID_AU_STATES
    )

    # Preserve DOB digits even when calendar date is invalid
    out["dob_norm"] = _normalize_text(out["date_of_birth"])
    parsed_dob = pd.to_datetime(out["dob_norm"], format="%Y%m%d", errors="coerce")
    out["dob_is_valid"] = parsed_dob.notna()

    # Build sorted full name only when both parts exist (prevents 1-token collisions)
    both_names = out["given_name_norm"].notna() & out["surname_norm"].notna()
    out["name_sorted"] = pd.Series(np.nan, index=out.index, dtype="object")
    out.loc[both_names, "name_sorted"] = [
        " ".join(sorted((g, s)))
        for g, s in zip(
            out.loc[both_names, "given_name_norm"],
            out.loc[both_names, "surname_norm"],
        )
    ]

    # Safety check: raw columns must stay unchanged
    for col in df.columns:
        assert out[col].equals(df[col]), f"Raw column modified: {col}"

    return out


if __name__ == "__main__":
    from src.load_data import load_dataset_with_splits

    raw_df, meta = load_dataset_with_splits()
    train_mask = meta["split"] == "train"
    train_raw = raw_df.loc[train_mask]
    train_meta = meta.loc[train_mask]

    cleaned = clean_records(train_raw)
    new_cols = [c for c in cleaned.columns if c not in train_raw.columns]
    print(f"Raw cols preserved: {len(train_raw.columns)} | New cols added: {len(new_cols)}")
    print(f"state_is_invalid_typo rows: {int(cleaned['state_is_invalid_typo'].sum())}")
    print(f"dob_norm non-null: {int(cleaned['dob_norm'].notna().sum())} | dob_is_valid: {int(cleaned['dob_is_valid'].sum())}")
    print(f"name_sorted populated: {int(cleaned['name_sorted'].notna().sum())}/{len(cleaned)}")

    # 1. Punctuation / non-alphanumeric scan on text columns
    print("\nNon-alphanumeric chars (excluding space) in train:")
    for col in TEXT_COLS:
        chars = set()
        for val in cleaned[f"{col}_norm"].dropna():
            chars.update(re.findall(r"[^a-z0-9 ]", val))
        print(f"  {col}: {sorted(chars)}")

    # 2. Valid DOB year range & top repeated DOBs (sentinel check)
    valid_dates = pd.to_datetime(
        cleaned.loc[cleaned["dob_is_valid"], "dob_norm"], format="%Y%m%d"
    )
    print(f"\nValid DOB year range: {valid_dates.dt.year.min()} - {valid_dates.dt.year.max()}")
    print("Top 5 DOBs:", cleaned["dob_norm"].value_counts().head(5).to_dict())

    # 3. Compare ordered name vs name_sorted cross-entity collisions
    for label, series in [
        (
            "ordered_name",
            cleaned["given_name_norm"].where(cleaned["name_sorted"].notna())
            + " "
            + cleaned["surname_norm"].where(cleaned["name_sorted"].notna()),
        ),
        ("name_sorted", cleaned["name_sorted"]),
    ]:
        tmp = pd.DataFrame({"key": series, "entity_id": train_meta["entity_id"]}).dropna()
        blk_sizes = tmp.groupby("key").size()
        pair_counts = tmp.groupby(["key", "entity_id"]).size()
        true_p = int((pair_counts * (pair_counts - 1) // 2).sum())
        total_p = int((blk_sizes * (blk_sizes - 1) // 2).sum())
        print(
            f"  {label}: blocks={len(blk_sizes)} | max_blk={int(blk_sizes.max())} "
            f"| true_pairs={true_p} | false_pairs={total_p - true_p}"
        )