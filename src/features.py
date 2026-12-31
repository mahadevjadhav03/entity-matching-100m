"""Pairwise feature extraction for entity resolution."""

import pandas as pd
from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler

NO_ID_SIM_FEATURES = [
    "given_name_jw",
    "surname_jw",
    "name_swapped_flag",
    "street_num_exact",
    "address_1_jw",
    "address_2_jw",
    "suburb_jw",
    "postcode_sim",
    "state_sim",
    "dob_sim",
]

MISSING_FEATURES = [
    "given_name_missing",
    "surname_missing",
    "street_num_missing",
    "address_1_missing",
    "address_2_missing",
    "suburb_missing",
    "state_missing",
    "dob_missing",
]

NO_ID_MODEL_FEATURES = NO_ID_SIM_FEATURES + MISSING_FEATURES + ["n_fields_compared"]
WITH_ID_MODEL_FEATURES = NO_ID_MODEL_FEATURES + ["soc_sec_id_sim"]

FORBIDDEN_FEATURES = {"rec_id", "id_a", "id_b", "entity_id", "label", "pair_kind"}
assert FORBIDDEN_FEATURES.isdisjoint(WITH_ID_MODEL_FEATURES), "Forbidden column in features!"


def _is_present(val: object) -> bool:
    return bool(pd.notna(val))


def _jw(a: object, b: object) -> float:
    return float(JaroWinkler.normalized_similarity(str(a), str(b)))


def _dl(a: object, b: object) -> float:
    return float(DamerauLevenshtein.normalized_similarity(str(a), str(b)))


def _exact(a: object, b: object) -> float:
    if _is_present(a) and _is_present(b):
        return 1.0 if a == b else 0.0
    return 0.0


def build_pair_features(
    clean_df: pd.DataFrame,
    pairs: set[tuple[str, str]],
    meta: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build deterministic pairwise similarity, missingness, and baseline columns."""
    records = clean_df.to_dict("index")
    entity_map = meta["entity_id"].to_dict() if meta is not None else None
    type_map = meta["record_type"].to_dict() if meta is not None else None

    rows: list[dict[str, object]] = []
    for id_a, id_b in sorted(pairs):
        ra = records[id_a]
        rb = records[id_b]

        ga, gb = ra["given_name_norm"], rb["given_name_norm"]
        sa, sb = ra["surname_norm"], rb["surname_norm"]
        g_miss = not (_is_present(ga) and _is_present(gb))
        s_miss = not (_is_present(sa) and _is_present(sb))

        # Align swapped names only when all 4 name fields are present
        swap_flag = 0.0
        if not g_miss and not s_miss:
            ord_g, ord_s = _jw(ga, gb), _jw(sa, sb)
            swp_g, swp_s = _jw(ga, sb), _jw(sa, gb)
            if (swp_g + swp_s) / 2.0 - (ord_g + ord_s) / 2.0 > 0.05:
                given_jw, surname_jw = swp_g, swp_s
                swap_flag = 1.0
            else:
                given_jw, surname_jw = ord_g, ord_s
        else:
            given_jw = 0.0 if g_miss else _jw(ga, gb)
            surname_jw = 0.0 if s_miss else _jw(sa, sb)

        sn_a, sn_b = ra["street_number_norm"], rb["street_number_norm"]
        a1_a, a1_b = ra["address_1_compact"], rb["address_1_compact"]
        a2_a, a2_b = ra["address_2_compact"], rb["address_2_compact"]
        sub_a, sub_b = ra["suburb_norm"], rb["suburb_norm"]
        pc_a, pc_b = ra["postcode_norm"], rb["postcode_norm"]
        st_a, st_b = ra["state_norm"], rb["state_norm"]
        dob_a, dob_b = ra["dob_norm"], rb["dob_norm"]
        soc_a, soc_b = ra["soc_sec_id_norm"], rb["soc_sec_id_norm"]

        sn_miss = not (_is_present(sn_a) and _is_present(sn_b))
        a1_miss = not (_is_present(a1_a) and _is_present(a1_b))
        a2_miss = not (_is_present(a2_a) and _is_present(a2_b))
        sub_miss = not (_is_present(sub_a) and _is_present(sub_b))
        pc_miss = not (_is_present(pc_a) and _is_present(pc_b))
        st_miss = not (_is_present(st_a) and _is_present(st_b))
        dob_miss = not (_is_present(dob_a) and _is_present(dob_b))
        soc_miss = not (_is_present(soc_a) and _is_present(soc_b))

        n_compared = sum(
            not m
            for m in (g_miss, s_miss, sn_miss, a1_miss, a2_miss, sub_miss, pc_miss, st_miss, dob_miss)
        )

        row: dict[str, object] = {
            "id_a": id_a,
            "id_b": id_b,
            "given_name_jw": given_jw,
            "surname_jw": surname_jw,
            "name_swapped_flag": swap_flag,
            "street_num_exact": _exact(sn_a, sn_b),
            "address_1_jw": 0.0 if a1_miss else _jw(a1_a, a1_b),
            "address_2_jw": 0.0 if a2_miss else _jw(a2_a, a2_b),
            "suburb_jw": 0.0 if sub_miss else _jw(sub_a, sub_b),
            "postcode_sim": 0.0 if pc_miss else _dl(pc_a, pc_b),
            "state_sim": 0.0 if st_miss else _dl(st_a, st_b),
            "dob_sim": 0.0 if dob_miss else _dl(dob_a, dob_b),
            "soc_sec_id_sim": 0.0 if soc_miss else _dl(soc_a, soc_b),
            "given_name_missing": float(g_miss),
            "surname_missing": float(s_miss),
            "street_num_missing": float(sn_miss),
            "address_1_missing": float(a1_miss),
            "address_2_missing": float(a2_miss),
            "suburb_missing": float(sub_miss),
            "state_missing": float(st_miss),
            "dob_missing": float(dob_miss),
            "n_fields_compared": float(n_compared),
            # Exact-agreement columns reserved for rule baseline and error audit
            "base_name_exact": _exact(ra["name_sorted"], rb["name_sorted"]),
            "base_dob_exact": _exact(dob_a, dob_b),
            "base_postcode_exact": _exact(pc_a, pc_b),
            "base_addr1_exact": _exact(a1_a, a1_b),
            "base_soc_id_exact": _exact(soc_a, soc_b),
        }

        if entity_map is not None and type_map is not None:
            is_match = entity_map[id_a] == entity_map[id_b]
            row["label"] = int(is_match)
            if not is_match:
                row["pair_kind"] = "non-match"
            elif type_map[id_a] == "org" or type_map[id_b] == "org":
                row["pair_kind"] = "org-dup"
            else:
                row["pair_kind"] = "dup-dup"

        rows.append(row)

    feat_df = pd.DataFrame(rows)
    assert not feat_df[WITH_ID_MODEL_FEATURES].isna().any().any(), "NaN found in model features!"
    return feat_df


if __name__ == "__main__":
    import time

    from src.blocking import build_candidate_pairs
    from src.clean import clean_records
    from src.load_data import load_dataset_with_splits

    raw_df, meta = load_dataset_with_splits()
    train_mask = meta["split"] == "train"
    train_clean = clean_records(raw_df.loc[train_mask])
    train_meta = meta.loc[train_mask]

    pairs = build_candidate_pairs(train_clean, "exact_no_id+tri2", tri_cap=20)
    t0 = time.perf_counter()
    feat_df = build_pair_features(train_clean, pairs, train_meta)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"Features shape: {feat_df.shape} | Built in {elapsed_ms:.1f} ms")
    print(f"No-ID features: {len(NO_ID_MODEL_FEATURES)} | With-ID features: {len(WITH_ID_MODEL_FEATURES)}")
    print("Pair kinds:", feat_df["pair_kind"].value_counts().to_dict())
    print("\nMean feature values (label=0 vs label=1):")
    summary = feat_df.groupby("label")[WITH_ID_MODEL_FEATURES].mean().T.round(3)
    summary.columns = ["non_match", "match"]
    print(summary.to_string())