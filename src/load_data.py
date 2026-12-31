"""Utilities for loading, verifying, and splitting the Febrl3 dataset."""

import pandas as pd
from recordlinkage.datasets import load_febrl3
from sklearn.model_selection import train_test_split

REC_ID_PATTERN = r"^rec-(\d+)-(org|dup-\d+)$"
DEFAULT_SEED = 42


def load_raw_febrl3(return_links: bool = False):
    """Load raw Febrl3 records (and optional true-link MultiIndex)."""
    if return_links:
        df, links = load_febrl3(return_links=True)
        return df.copy(), links
    return load_febrl3().copy()


def parse_rec_id(rec_id_index: pd.Index) -> pd.DataFrame:
    """Extract entity_id and record_type from rec_id with strict validation."""
    rec_ids = rec_id_index.to_series(index=rec_id_index, name="rec_id").astype(str)
    parsed = rec_ids.str.extract(REC_ID_PATTERN)
    parsed.columns = ["entity_id", "record_type"]

    bad_ids = rec_ids[parsed["entity_id"].isna()].tolist()
    if bad_ids:
        raise ValueError(f"Unmatched rec_id format(s): {bad_ids[:10]}")

    parsed["entity_id"] = parsed["entity_id"].astype(int)
    return parsed


def verify_entity_ids_with_links(
    entity_ids: pd.Series, links: pd.MultiIndex
) -> dict[str, int]:
    """Cross-check parsed entity_id clusters against official Febrl3 links."""
    official_pairs = set()
    self_pairs = 0
    for id_a, id_b in links:
        if id_a == id_b:
            self_pairs += 1
            continue
        pair = (id_a, id_b) if id_a < id_b else (id_b, id_a)
        official_pairs.add(pair)

    derived_pairs = set()
    for _, group_ids in entity_ids.groupby(entity_ids).groups.items():
        ids = sorted(group_ids)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                derived_pairs.add((ids[i], ids[j]))

    return {
        "raw_links_len": len(links),
        "self_pairs": self_pairs,
        "official_unique_pairs": len(official_pairs),
        "derived_unique_pairs": len(derived_pairs),
        "only_in_official": len(official_pairs - derived_pairs),
        "only_in_derived": len(derived_pairs - official_pairs),
    }


def assign_entity_splits(
    meta: pd.DataFrame, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    """Assign entity-disjoint 60/20/20 splits stratified by cluster size."""
    entity_df = (
        meta.groupby("entity_id")
        .size()
        .rename("cluster_size")
        .reset_index()
        .sort_values("entity_id")
    )

    train_ent, temp_ent = train_test_split(
        entity_df,
        test_size=0.4,
        stratify=entity_df["cluster_size"],
        random_state=seed,
    )
    val_ent, test_ent = train_test_split(
        temp_ent,
        test_size=0.5,
        stratify=temp_ent["cluster_size"],
        random_state=seed,
    )

    split_map = {}
    for eid in train_ent["entity_id"]:
        split_map[eid] = "train"
    for eid in val_ent["entity_id"]:
        split_map[eid] = "val"
    for eid in test_ent["entity_id"]:
        split_map[eid] = "test"

    out = meta.copy()
    out["split"] = out["entity_id"].map(split_map)

    assert out["split"].notna().all(), "Found unassigned records."
    assert set(out["split"].unique()) == {"train", "val", "test"}

    train_ids = set(out.loc[out["split"] == "train", "entity_id"])
    val_ids = set(out.loc[out["split"] == "val", "entity_id"])
    test_ids = set(out.loc[out["split"] == "test", "entity_id"])
    assert train_ids.isdisjoint(val_ids), "Train/val entity overlap!"
    assert train_ids.isdisjoint(test_ids), "Train/test entity overlap!"
    assert val_ids.isdisjoint(test_ids), "Val/test entity overlap!"
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(entity_df)

    return out


def summarize_splits(meta: pd.DataFrame) -> pd.DataFrame:
    """Summarize entity, record, and true-pair counts per split."""
    rows = []
    total_records = len(meta)
    total_true_pairs = int(
        meta.groupby("entity_id").size().apply(lambda k: k * (k - 1) // 2).sum()
    )

    for split_name in ["train", "val", "test"]:
        sub = meta[meta["split"] == split_name]
        sizes = sub.groupby("entity_id").size()
        n_entities = len(sizes)
        n_records = len(sub)
        true_pairs = int(sizes.apply(lambda k: k * (k - 1) // 2).sum())
        possible_pairs = n_records * (n_records - 1) // 2
        rows.append(
            {
                "split": split_name,
                "entities": n_entities,
                "records": n_records,
                "rec_pct": round(100.0 * n_records / total_records, 2),
                "true_pairs": true_pairs,
                "pair_pct": round(100.0 * true_pairs / total_true_pairs, 2),
                "possible_pairs": possible_pairs,
                "pos_rate_pct": round(100.0 * true_pairs / possible_pairs, 4),
            }
        )
    return pd.DataFrame(rows)


def load_dataset_with_splits(
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single entry point returning raw Febrl3 features and verified split metadata."""
    raw_df = load_raw_febrl3(return_links=False)
    meta = parse_rec_id(raw_df.index)
    meta = assign_entity_splits(meta, seed=seed)
    assert raw_df.index.equals(meta.index), "Index mismatch between data and metadata."
    return raw_df, meta


if __name__ == "__main__":
    raw_df, links = load_raw_febrl3(return_links=True)
    meta = parse_rec_id(raw_df.index)
    check = verify_entity_ids_with_links(meta["entity_id"], links)
    print(f"Link cross-check ok: {check['only_in_official'] == 0 and check['only_in_derived'] == 0}")

    meta = assign_entity_splits(meta, seed=DEFAULT_SEED)
    print("\nSplit sanity assertions: PASSED")
    print("\nSplit summary:")
    print(summarize_splits(meta).to_string(index=False))

    print("\nCluster size x split:")
    cluster_meta = meta.groupby(["entity_id", "split"]).size().rename("cluster_size").reset_index()
    print(pd.crosstab(cluster_meta["cluster_size"], cluster_meta["split"])[["train", "val", "test"]])