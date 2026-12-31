"""End-to-end pipeline & recall evaluation on a harder ~10k synthetic dataset.

Models are trained strictly on Febrl3 train (with locked t=0.80 and guardrail
min_density=0.60 from validation) and evaluated out-of-distribution on a fresh
~10k synthetic dataset containing common-name skew, sentinel DOBs, household
lookalikes, cross-entity soc_sec_id collisions, and duplicate address moves.

All synthetic noise, skew, and collision rates are explicit test assumptions,
not calibrated measurements from a real 100M dataset.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.blocking import build_candidate_pairs, evaluate_pairs
from src.clean import clean_records
from src.cluster_eval import (
    _canon,
    cut_weakest_edge_if_sparse,
    evaluate_clustering,
)
from src.features import (
    NO_ID_MODEL_FEATURES,
    WITH_ID_MODEL_FEATURES,
    build_pair_features,
)
from src.load_data import load_dataset_with_splits
from src.scale_bench import get_process_memory_mb
from src.train import (
    compute_metrics,
    fit_logreg,
    rule_baseline_pred,
    total_true_pairs,
)

SEED = 42
N_ENTITIES = 4_050  # ~10k records under Febrl3-like cluster sizes (1..6)
CLUSTER_SIZES = [1, 2, 3, 4, 5, 6]
CLUSTER_PROBS = [0.4175, 0.184, 0.128, 0.106, 0.0805, 0.084]

LOCKED_THRESHOLD = 0.80
MIN_DENSITY = 0.60
TRI_CAP = 20
MAX_PAIRS_BUDGET = 500_000

HOUSEHOLD_FRAC = 0.05
SSN_COLLISION_FRAC = 0.02
SENTINEL_DOB_FRAC = 0.01
ADDR_MOVE_FRAC = 0.05
NAME_SWAP_FRAC = 0.04

STATES = ["nsw", "vic", "qld", "wa", "sa", "tas", "act", "nt"]
STATE_TYPOS = ["nws", "vci", "qls", "aw", "as", "tsa", "atc", "tn"]
STREET_TYPES = ["street", "road", "crescent", "place", "avenue", "circuit", "close", "drive"]
COMMON_SURNAMES = ["white", "smith", "clarke", "jones", "brown", "taylor", "wilson", "ryan", "lee", "walker"]
COMMON_GIVEN = ["james", "amber", "emily", "liam", "olivia", "noah", "jack", "chloe", "lucas", "grace"]
SYL_A = ["al", "ba", "ca", "da", "el", "fa", "ga", "ha", "ja", "ka", "la", "ma", "na", "pa", "ra", "sa", "ta", "va", "wi", "zo"]
SYL_B = ["be", "co", "di", "en", "fi", "go", "hi", "in", "ke", "lo", "me", "ni", "or", "pe", "ri", "so", "te", "ur", "va", "yn"]
SYL_C = ["ton", "son", "ley", "ford", "well", "ham", "den", "man", "wood", "field", "burn", "ridge", "vale", "more", "land", "wick"]

RAW_COLS = [
    "given_name",
    "surname",
    "street_number",
    "address_1",
    "address_2",
    "suburb",
    "postcode",
    "state",
    "date_of_birth",
    "soc_sec_id",
]


def _make_pool(rng: np.random.Generator, n: int, seed_words: list[str]) -> list[str]:
    seen = set(seed_words)
    pool = list(seed_words)
    while len(pool) < n:
        w = (
            str(rng.choice(SYL_A))
            + str(rng.choice(SYL_B))
            + str(rng.choice(SYL_C if rng.random() < 0.7 else SYL_B))
        )
        if w not in seen:
            seen.add(w)
            pool.append(w)
    return pool


def _zipf_idx(rng: np.random.Generator, size: int, card: int, exp: float) -> np.ndarray:
    ranks = np.arange(1, card + 1, dtype=np.float64)
    w = 1.0 / (ranks**exp)
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return np.minimum(np.searchsorted(cdf, rng.random(size)), card - 1)


def _rand_dob(rng: np.random.Generator) -> str:
    y = int(rng.integers(1900, 2000))
    m = int(rng.integers(1, 13))
    d = int(rng.integers(1, 29))
    return f"{y:04d}{m:02d}{d:02d}"


def _text_typo(s: str, rng: np.random.Generator) -> str:
    if len(s) <= 2:
        return s
    op = int(rng.integers(0, 4))
    i = int(rng.integers(0, len(s)))
    if op == 0:
        out = s[:i] + s[i + 1 :]
    elif op == 1:
        ch = chr(int(rng.integers(ord("a"), ord("z") + 1)))
        out = s[:i] + ch + s[i + 1 :]
    elif op == 2:
        ch = chr(int(rng.integers(ord("a"), ord("z") + 1)))
        out = s[:i] + ch + s[i:]
    else:
        j = min(i, len(s) - 2)
        out = s[:j] + s[j + 1] + s[j] + s[j + 2 :]
    out = out.strip()
    return out if out else s


def _addr_artifact(s: str, rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.15:
        return s.replace(" ", "")
    if r < 0.25 and len(s) >= 6:
        k = int(rng.integers(2, len(s) - 2))
        if s[k - 1] != " " and s[k] != " ":
            return s[:k] + " " + s[k:]
    if r < 0.45:
        return _text_typo(s, rng)
    return s


def _digit_typo(s: str, rng: np.random.Generator, max_edits: int = 2) -> str:
    chars = list(s)
    for _ in range(int(rng.integers(1, max_edits + 1))):
        if rng.random() < 0.5 and len(chars) >= 2:
            j = int(rng.integers(0, len(chars) - 1))
            chars[j], chars[j + 1] = chars[j + 1], chars[j]
        else:
            j = int(rng.integers(0, len(chars)))
            chars[j] = str(int(rng.integers(0, 10)))
    return "".join(chars)


def _missing(val: object, prob: float, rng: np.random.Generator) -> object:
    return np.nan if rng.random() < prob else val


def generate_synthetic_10k(
    seed: int = SEED,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    set[tuple[str, str]],
    set[tuple[str, str]],
    set[str],
    set[str],
]:
    """Generate ~10k synthetic records with ground truth and hard negative/positive tags."""
    rng = np.random.default_rng(seed)

    given_pool = _make_pool(rng, 1_500, COMMON_GIVEN)
    surname_pool = _make_pool(rng, 2_500, COMMON_SURNAMES)
    street_pool = _make_pool(rng, 2_000, [])
    suburb_pool = _make_pool(rng, 1_200, [])
    addr2_pool = [f"{w} bldg" for w in _make_pool(rng, 400, [])]
    pc_pool = [f"{2000 + i * 5:04d}" for i in range(950)]

    sizes = rng.choice(CLUSTER_SIZES, size=N_ENTITIES, p=CLUSTER_PROBS)
    g_idx = _zipf_idx(rng, N_ENTITIES, len(given_pool), exp=0.70)
    s_idx = _zipf_idx(rng, N_ENTITIES, len(surname_pool), exp=0.75)
    pc_idx = _zipf_idx(rng, N_ENTITIES, len(pc_pool), exp=0.55)
    ssn_vals = rng.choice(9_000_000, size=N_ENTITIES, replace=False) + 1_000_000

    # Base canonical entities
    entities: list[dict[str, str]] = []
    for eid in range(N_ENTITIES):
        st_name = f"{street_pool[int(rng.integers(0, len(street_pool)))]} {rng.choice(STREET_TYPES)}"
        entities.append(
            {
                "given_name": given_pool[int(g_idx[eid])],
                "surname": surname_pool[int(s_idx[eid])],
                "street_number": str(int(rng.integers(1, 500))),
                "address_1": st_name,
                "address_2": str(rng.choice(addr2_pool)),
                "suburb": suburb_pool[int(rng.integers(0, len(suburb_pool)))],
                "postcode": pc_pool[int(pc_idx[eid])],
                "state": str(rng.choice(STATES)),
                "date_of_birth": _rand_dob(rng),
                "soc_sec_id": f"{int(ssn_vals[eid]):07d}",
            }
        )

    def _ent_id(i: int) -> str:
        return f"ent-{i}"

    # Inject distinct household lookalike pairs (same surname + full address, diff given/DOB/SSN)
    perm = rng.permutation(N_ENTITIES).tolist()
    n_hh = int(HOUSEHOLD_FRAC * N_ENTITIES)
    n_coll = int(SSN_COLLISION_FRAC * N_ENTITIES)
    used: set[int] = set()
    household_ent_pairs: set[tuple[str, str]] = set()
    ssn_coll_ent_pairs: set[tuple[str, str]] = set()

    addr_fields = ("surname", "street_number", "address_1", "address_2", "suburb", "postcode", "state")
    cursor = 0
    for _ in range(n_hh):
        src, dst = perm[cursor], perm[cursor + 1]
        cursor += 2
        used.update((src, dst))
        for col in addr_fields:
            entities[dst][col] = entities[src][col]
        # Guarantee different given_name so lookalike is truly a different person
        while entities[dst]["given_name"] == entities[src]["given_name"]:
            entities[dst]["given_name"] = given_pool[int(rng.integers(0, len(given_pool)))]
        household_ent_pairs.add(_canon(_ent_id(src), _ent_id(dst)))

    # Inject cross-entity soc_sec_id collisions (disjoint from household pairs)
    for _ in range(n_coll):
        src, dst = perm[cursor], perm[cursor + 1]
        cursor += 2
        used.update((src, dst))
        entities[dst]["soc_sec_id"] = entities[src]["soc_sec_id"]
        ssn_coll_ent_pairs.add(_canon(_ent_id(src), _ent_id(dst)))

    raw_rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, str]] = []
    rec_ids: list[str] = []
    moved_recs: set[str] = set()
    ssn_mutated_recs: set[str] = set()

    for eid, base in enumerate(entities):
        ent_str = _ent_id(eid)
        # org record (matching Febrl3-like missingness rates)
        org_id = f"syn-{eid}-org"
        rec_ids.append(org_id)
        org_dob = "19000101" if rng.random() < SENTINEL_DOB_FRAC else base["date_of_birth"]
        org_state = str(rng.choice(STATE_TYPOS)) if rng.random() < 0.015 else base["state"]
        raw_rows.append(
            {
                "given_name": _missing(base["given_name"], 0.03, rng),
                "surname": _missing(base["surname"], 0.018, rng),
                "street_number": _missing(base["street_number"], 0.048, rng),
                "address_1": _missing(base["address_1"], 0.033, rng),
                "address_2": _missing(base["address_2"], 0.13, rng),
                "suburb": _missing(base["suburb"], 0.014, rng),
                "postcode": base["postcode"],
                "state": _missing(org_state, 0.015, rng),
                "date_of_birth": _missing(org_dob, 0.027, rng),
                "soc_sec_id": base["soc_sec_id"],
            }
        )
        meta_rows.append({"entity_id": ent_str, "record_type": "org"})

        # dup records
        for d in range(int(sizes[eid]) - 1):
            dup_id = f"syn-{eid}-dup-{d}"
            rec_ids.append(dup_id)

            g = _text_typo(base["given_name"], rng) if rng.random() < 0.25 else base["given_name"]
            s = _text_typo(base["surname"], rng) if rng.random() < 0.25 else base["surname"]
            if rng.random() < NAME_SWAP_FRAC:
                g, s = s, g

            if rng.random() < ADDR_MOVE_FRAC:
                moved_recs.add(dup_id)
                sn = str(int(rng.integers(1, 500)))
                a1 = f"{street_pool[int(rng.integers(0, len(street_pool)))]} {rng.choice(STREET_TYPES)}"
                a2 = str(rng.choice(addr2_pool))
                sub = suburb_pool[int(rng.integers(0, len(suburb_pool)))]
                pc = pc_pool[int(rng.integers(0, len(pc_pool)))]
                st = str(rng.choice(STATES))
            else:
                sn = str(int(rng.integers(1, 500))) if rng.random() < 0.15 else base["street_number"]
                a1 = _addr_artifact(base["address_1"], rng)
                a2 = _text_typo(base["address_2"], rng) if rng.random() < 0.25 else base["address_2"]
                sub = _text_typo(base["suburb"], rng) if rng.random() < 0.22 else base["suburb"]
                pc = _digit_typo(base["postcode"], rng, max_edits=1) if rng.random() < 0.15 else base["postcode"]
                st = str(rng.choice(STATE_TYPOS)) if rng.random() < 0.02 else (
                    str(rng.choice(STATES)) if rng.random() < 0.05 else base["state"]
                )

            r_dob = rng.random()
            if r_dob < SENTINEL_DOB_FRAC:
                dob = "19000101"
            elif r_dob < SENTINEL_DOB_FRAC + 0.02:
                dob = _rand_dob(rng)
            elif r_dob < SENTINEL_DOB_FRAC + 0.10:
                dob = _digit_typo(base["date_of_birth"], rng, max_edits=2)
            else:
                dob = base["date_of_birth"]

            r_ssn = rng.random()
            if r_ssn < 0.05:
                ssn = f"{int(rng.integers(1_000_000, 10_000_000)):07d}"
                ssn_mutated_recs.add(dup_id)
            elif r_ssn < 0.13:
                ssn = _digit_typo(base["soc_sec_id"], rng, max_edits=2)
                ssn_mutated_recs.add(dup_id)
            else:
                ssn = base["soc_sec_id"]

            raw_rows.append(
                {
                    "given_name": _missing(g, 0.03, rng),
                    "surname": _missing(s, 0.018, rng),
                    "street_number": _missing(sn, 0.048, rng),
                    "address_1": _missing(a1, 0.033, rng),
                    "address_2": _missing(a2, 0.13, rng),
                    "suburb": _missing(sub, 0.014, rng),
                    "postcode": pc,
                    "state": _missing(st, 0.015, rng),
                    "date_of_birth": _missing(dob, 0.027, rng),
                    "soc_sec_id": ssn,
                }
            )
            meta_rows.append({"entity_id": ent_str, "record_type": "dup"})

    raw_df = pd.DataFrame(raw_rows, index=pd.Index(rec_ids, name="rec_id"), columns=RAW_COLS)
    meta = pd.DataFrame(meta_rows, index=pd.Index(rec_ids, name="rec_id"))
    return raw_df, meta, household_ent_pairs, ssn_coll_ent_pairs, moved_recs, ssn_mutated_recs


def _fp_breakdown(
    ev_df: pd.DataFrame,
    y_pred: np.ndarray,
    entity_map: dict[str, str],
    hh_pairs: set[tuple[str, str]],
    coll_pairs: set[tuple[str, str]],
) -> dict[str, int]:
    y_true = ev_df["label"].to_numpy()
    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    counts = {"household": 0, "ssn_collision": 0, "other": 0}
    for i in fp_idx:
        ep = _canon(entity_map[str(ev_df.iloc[i]["id_a"])], entity_map[str(ev_df.iloc[i]["id_b"])])
        if ep in hh_pairs:
            counts["household"] += 1
        elif ep in coll_pairs:
            counts["ssn_collision"] += 1
        else:
            counts["other"] += 1
    return counts


def _slice_recall(
    ev_df: pd.DataFrame,
    y_pred: np.ndarray,
    flagged_recs: set[str],
    meta: pd.DataFrame,
) -> tuple[int, int]:
    entity_map = meta["entity_id"].to_dict()
    ent_to_recs: dict[str, list[str]] = {}
    for rid, eid in entity_map.items():
        ent_to_recs.setdefault(eid, []).append(rid)

    total = 0
    true_set: set[tuple[str, str]] = set()
    for rid in flagged_recs:
        eid = entity_map[rid]
        for other in ent_to_recs[eid]:
            if other != rid:
                p = _canon(rid, other)
                if p not in true_set:
                    true_set.add(p)
                    total += 1

    pred_pos = {
        _canon(str(ev_df.iloc[i]["id_a"]), str(ev_df.iloc[i]["id_b"]))
        for i in np.where(y_pred == 1)[0]
    }
    caught = len(true_set & pred_pos)
    return caught, total


def main() -> None:
    timings: dict[str, float] = {}

    # 1. Fit frozen models strictly on Febrl3 train
    t0 = time.perf_counter()
    f_raw, f_meta = load_dataset_with_splits()
    tr_clean = clean_records(f_raw.loc[f_meta["split"] == "train"])
    tr_meta = f_meta.loc[f_meta["split"] == "train"]
    tr_no_pairs = build_candidate_pairs(tr_clean, "exact_no_id+tri2", tri_cap=TRI_CAP)
    tr_id_pairs = build_candidate_pairs(tr_clean, "exact_with_id+tri2", tri_cap=TRI_CAP)
    tr_no = build_pair_features(tr_clean, tr_no_pairs, tr_meta)
    tr_id = build_pair_features(tr_clean, tr_id_pairs, tr_meta)
    model_a = fit_logreg(tr_no, NO_ID_MODEL_FEATURES)
    model_b = fit_logreg(tr_no, WITH_ID_MODEL_FEATURES)
    model_c = fit_logreg(tr_id, WITH_ID_MODEL_FEATURES)
    timings["fit_febrl3_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    # 2. Generate ~10k harder synthetic dataset
    t0 = time.perf_counter()
    syn_raw, syn_meta, hh_pairs, coll_pairs, moved_recs, ssn_mut_recs = generate_synthetic_10k(SEED)
    n_recs = len(syn_raw)
    n_true = total_true_pairs(syn_meta)
    timings["gen_10k_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    print(
        f"Synthetic 10k set: n={n_recs:,} recs | {N_ENTITIES:,} entities | true_pairs={n_true:,} "
        f"| hh_ent_pairs={len(hh_pairs)} | ssn_coll_ent_pairs={len(coll_pairs)} "
        f"| moved_dups={len(moved_recs)} | ssn_mutated_dups={len(ssn_mut_recs)}"
    )

    # 3. Clean
    t0 = time.perf_counter()
    syn_clean = clean_records(syn_raw)
    timings["clean_10k_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    # 4. Blocking (fixed tri_cap=20 ~0.20% DF at 10k)
    t0 = time.perf_counter()
    pairs_no_id = build_candidate_pairs(syn_clean, "exact_no_id+tri2", tri_cap=TRI_CAP)
    pairs_with_id = build_candidate_pairs(syn_clean, "exact_with_id+tri2", tri_cap=TRI_CAP)
    timings["block_10k_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    blk_no = evaluate_pairs(pairs_no_id, syn_meta)
    blk_id = evaluate_pairs(pairs_with_id, syn_meta)
    print(f"\nBlocking (tri_cap={TRI_CAP}, ~{100.0*TRI_CAP/n_recs:.2f}% DF):")
    print(f"  exact_no_id+tri2  : {blk_no}")
    print(f"  exact_with_id+tri2: {blk_id}")

    if len(pairs_with_id) > MAX_PAIRS_BUDGET:
        print(f"STOP_PAIR_BUDGET: {len(pairs_with_id):,} > {MAX_PAIRS_BUDGET:,}")
        return

    # 5. Feature build (compute no-ID set once + only extra pairs added by ID blocking)
    t0 = time.perf_counter()
    feat_no_id = build_pair_features(syn_clean, pairs_no_id, syn_meta)
    extra_pairs = pairs_with_id - pairs_no_id
    if extra_pairs:
        feat_extra = build_pair_features(syn_clean, extra_pairs, syn_meta)
        feat_with_id = pd.concat([feat_no_id, feat_extra], ignore_index=True)
    else:
        feat_with_id = feat_no_id.copy()
    timings["features_10k_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    # 6. Score + cluster + guardrail
    entity_map = syn_meta["entity_id"].to_dict()
    rows: list[dict[str, object]] = []
    fp_details: list[str] = []

    configs = [
        ("baseline_no_id", feat_no_id, None, None, False),
        ("baseline_with_id", feat_with_id, None, None, True),
        ("RunA_noID", feat_no_id, model_a, NO_ID_MODEL_FEATURES, False),
        ("RunB_ID_mod", feat_no_id, model_b, WITH_ID_MODEL_FEATURES, True),
        ("RunC_ID_blk+mod", feat_with_id, model_c, WITH_ID_MODEL_FEATURES, True),
    ]

    t_score_start = time.perf_counter()
    for name, ev_df, model, cols, with_id_rule in configs:
        y_true = ev_df["label"].to_numpy()
        if model is None:
            probs = None
            y_pred = rule_baseline_pred(ev_df, with_id=with_id_rule)
        else:
            probs = model.predict_proba(ev_df[cols])[:, 1]
            y_pred = (probs >= LOCKED_THRESHOLD).astype(int)

        pm = compute_metrics(y_true, y_pred, n_true)
        pos_idx = np.where(y_pred == 1)[0]
        edges = [(str(ev_df.iloc[i]["id_a"]), str(ev_df.iloc[i]["id_b"])) for i in pos_idx]
        cm_raw = evaluate_clustering(edges, syn_meta, n_true)
        fp_src = _fp_breakdown(ev_df, y_pred, entity_map, hh_pairs, coll_pairs)

        row: dict[str, object] = {
            "run": name,
            "p_tp": pm["tp"],
            "p_fp": pm["fp"],
            "fn_cand": pm["fn_cand"],
            "fn_blk": pm["fn_blk"],
            "p_prec%": pm["prec%"],
            "p_rec%": pm["e2e_rec%"],
            "p_f05%": pm["e2e_f05%"],
            "cl_tp": cm_raw["cl_tp"],
            "cl_fp": cm_raw["cl_fp"],
            "impure": cm_raw["impure"],
            "harm_ind": cm_raw["harm_ind"],
            "max_sz": cm_raw["max_sz"],
            "cl_f05%": cm_raw["cl_f05%"],
            "fp_hh": fp_src["household"],
            "fp_coll": fp_src["ssn_collision"],
            "fp_oth": fp_src["other"],
        }

        if probs is not None:
            weighted = {
                _canon(str(ev_df.iloc[i]["id_a"]), str(ev_df.iloc[i]["id_b"])): float(probs[i])
                for i in pos_idx
            }
            kept, dropped = cut_weakest_edge_if_sparse(weighted, min_density=MIN_DENSITY)
            cm_grd = evaluate_clustering(list(kept.keys()), syn_meta, n_true)
            row["grd_cuts"] = len(dropped)
            row["grd_cl_fp"] = cm_grd["cl_fp"]
            row["grd_cl_f05%"] = cm_grd["cl_f05%"]

            mv_c, mv_t = _slice_recall(ev_df, y_pred, moved_recs, syn_meta)
            sm_c, sm_t = _slice_recall(ev_df, y_pred, ssn_mut_recs, syn_meta)
            fp_details.append(
                f"  {name}: addr_move_pair_rec={mv_c}/{mv_t} ({100.0*mv_c/mv_t:.1f}%) "
                f"| mutated_ssn_pair_rec={sm_c}/{sm_t} ({100.0*sm_c/sm_t:.1f}%) "
                f"| guardrail_cuts={len(dropped)}"
            )
        else:
            row["grd_cuts"] = 0
            row["grd_cl_fp"] = cm_raw["cl_fp"]
            row["grd_cl_f05%"] = cm_raw["cl_f05%"]

        rows.append(row)

    timings["score_cluster_ms"] = round((time.perf_counter() - t_score_start) * 1000.0, 1)
    rss_mb, peak_mb = get_process_memory_mb()

    res_df = pd.DataFrame(rows)
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 190)
    print(f"\nEnd-to-End 10k Synthetic Results (frozen Febrl3 models, t={LOCKED_THRESHOLD}, min_density={MIN_DENSITY}):")
    print(res_df.to_string(index=False))

    print("\nHard-Slice Pair Recall & Guardrail Summary:")
    for line in fp_details:
        print(line)

    print(f"\nStage timings (ms): {timings} | RSS={rss_mb} MB | Peak RSS={peak_mb} MB")

    out_path = Path("results") / "synthetic_10k_eval.csv"
    out_path.parent.mkdir(exist_ok=True)
    res_df.to_csv(out_path, index=False)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()