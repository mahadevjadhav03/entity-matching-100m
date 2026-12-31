"""One-shot final evaluation on the held-out test split (no tuning on test)."""

from pathlib import Path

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
from src.train import (
    compute_metrics,
    fit_logreg,
    rule_baseline_pred,
    total_true_pairs,
)

LOCKED_THRESHOLD = 0.80
SENSITIVITY_THRESHOLDS = (0.50, 0.90)
SHOW_COLS = [
    "given_name",
    "surname",
    "street_number",
    "address_1",
    "suburb",
    "postcode",
    "state",
    "date_of_birth",
    "soc_sec_id",
]


def _run_eval_row(
    name: str,
    eval_set: str,
    thr: float | str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ev_df: pd.DataFrame,
    ev_meta: pd.DataFrame,
    ev_true: int,
    probs: np.ndarray | None = None,
    apply_guardrail: bool = False,
) -> tuple[dict[str, object], list[tuple[str, str, float]]]:
    pm = compute_metrics(y_true, y_pred, ev_true)
    pos_idx = np.where(y_pred == 1)[0]
    edges = [(str(ev_df.iloc[i]["id_a"]), str(ev_df.iloc[i]["id_b"])) for i in pos_idx]
    dropped: list[tuple[str, str, float]] = []

    if apply_guardrail and probs is not None:
        weighted = {
            _canon(str(ev_df.iloc[i]["id_a"]), str(ev_df.iloc[i]["id_b"])): float(probs[i])
            for i in pos_idx
        }
        kept, dropped = cut_weakest_edge_if_sparse(weighted, min_density=0.60)
        edges = list(kept.keys())

    cm = evaluate_clustering(edges, ev_meta, ev_true)
    row: dict[str, object] = {
        "run": name,
        "eval": eval_set,
        "thr": thr,
        "p_tp": pm["tp"],
        "p_fp": pm["fp"],
        "fn_cand": pm["fn_cand"],
        "fn_blk": pm["fn_blk"],
        "p_prec%": pm["prec%"],
        "p_rec%": pm["e2e_rec%"],
        "p_f05%": pm["e2e_f05%"],
        "cl_tp": cm["cl_tp"],
        "cl_fp": cm["cl_fp"],
        "help_ind": cm["help_ind"],
        "harm_ind": cm["harm_ind"],
        "impure": cm["impure"],
        "max_sz": cm["max_sz"],
        "cl_f05%": cm["cl_f05%"],
    }
    return row, dropped


def _print_errors(
    title: str,
    ev_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    raw_df: pd.DataFrame,
) -> None:
    err_idx = np.where(y_true != y_pred)[0]
    print(f"\n=== {title}: {len(err_idx)} candidate errors ===")
    for i in err_idx[:10]:
        r = ev_df.iloc[i]
        a, b = str(r["id_a"]), str(r["id_b"])
        kind = "FP" if y_pred[i] == 1 else "FN"
        print(f"  [{kind}] {r['pair_kind']} | prob={probs[i]:.4f} | n_cmp={int(r['n_fields_compared'])}")
        print(f"    {a}: {raw_df.loc[a, SHOW_COLS].to_dict()}")
        print(f"    {b}: {raw_df.loc[b, SHOW_COLS].to_dict()}")


def main() -> None:
    raw_df, meta = load_dataset_with_splits()
    train_clean = clean_records(raw_df.loc[meta["split"] == "train"])
    train_meta = meta.loc[meta["split"] == "train"]
    test_clean = clean_records(raw_df.loc[meta["split"] == "test"])
    test_meta = meta.loc[meta["split"] == "test"]

    test_true = total_true_pairs(test_meta)
    test_cap = max(2, round((20 / len(train_clean)) * len(test_clean)))
    print(
        f"Held-out TEST split: n={len(test_clean)} | true_pairs={test_true} "
        f"| scaled_cap={test_cap} (~{2000.0/len(train_clean):.2f}% DF) | locked_thr={LOCKED_THRESHOLD}"
    )

    # Fit models strictly on train (matching val pipeline)
    tr_no_pairs = build_candidate_pairs(train_clean, "exact_no_id+tri2", tri_cap=20)
    tr_id_pairs = build_candidate_pairs(train_clean, "exact_with_id+tri2", tri_cap=20)
    tr_no = build_pair_features(train_clean, tr_no_pairs, train_meta)
    tr_id = build_pair_features(train_clean, tr_id_pairs, train_meta)

    model_a = fit_logreg(tr_no, NO_ID_MODEL_FEATURES)
    model_b = fit_logreg(tr_no, WITH_ID_MODEL_FEATURES)
    model_c = fit_logreg(tr_id, WITH_ID_MODEL_FEATURES)

    # Blocking evaluation on test
    pair_specs = {
        "no_id_c_scaled": ("exact_no_id+tri2", test_cap),
        "no_id_c20": ("exact_no_id+tri2", 20),
        "with_id_c_scaled": ("exact_with_id+tri2", test_cap),
    }
    blk_rows = []
    feat_sets: dict[str, pd.DataFrame] = {}
    for key, (strat, cap) in pair_specs.items():
        pset = build_candidate_pairs(test_clean, strat, tri_cap=cap)
        blk_rows.append({"eval": key, "cap": cap, **evaluate_pairs(pset, test_meta)})
        feat_sets[key] = build_pair_features(test_clean, pset, test_meta)

    print("\nTest Blocking Summary:")
    print(pd.DataFrame(blk_rows).to_string(index=False))

    rows: list[dict[str, object]] = []
    # Rule baselines
    for name, key, with_id in [
        ("baseline_no_id", "no_id_c_scaled", False),
        ("baseline_with_id", "with_id_c_scaled", True),
    ]:
        ev_df = feat_sets[key]
        pred = rule_baseline_pred(ev_df, with_id=with_id)
        r, _ = _run_eval_row(
            name, key, "rule", ev_df["label"].to_numpy(), pred, ev_df, test_meta, test_true
        )
        rows.append(r)

    # Primary locked runs (t=0.80) + guardrail check on scaled cap
    for name, model, cols, key in [
        ("RunA_noID", model_a, NO_ID_MODEL_FEATURES, "no_id_c_scaled"),
        ("RunA_noID", model_a, NO_ID_MODEL_FEATURES, "no_id_c20"),
        ("RunB_ID_mod", model_b, WITH_ID_MODEL_FEATURES, "no_id_c_scaled"),
        ("RunB_ID_mod", model_b, WITH_ID_MODEL_FEATURES, "no_id_c20"),
        ("RunC_ID_blk+mod", model_c, WITH_ID_MODEL_FEATURES, "with_id_c_scaled"),
    ]:
        ev_df = feat_sets[key]
        y_true = ev_df["label"].to_numpy()
        probs = model.predict_proba(ev_df[cols])[:, 1]
        pred = (probs >= LOCKED_THRESHOLD).astype(int)
        r, dropped = _run_eval_row(
            name, key, LOCKED_THRESHOLD, y_true, pred, ev_df, test_meta, test_true,
            probs=probs, apply_guardrail=True,
        )
        rows.append(r)
        if dropped:
            print(f"\nGuardrail fired on {name} ({key}, t={LOCKED_THRESHOLD}): {dropped}")
        if key == "no_id_c_scaled" and name in ("RunA_noID", "RunB_ID_mod"):
            _print_errors(f"{name} ({key}, t={LOCKED_THRESHOLD})", ev_df, y_true, pred, probs, raw_df)

    # Pre-registered sensitivity rows on primary test set (no re-tuning)
    sens_rows: list[dict[str, object]] = []
    ev_main = feat_sets["no_id_c_scaled"]
    y_main = ev_main["label"].to_numpy()
    for name, model, cols in [
        ("RunA_noID", model_a, NO_ID_MODEL_FEATURES),
        ("RunB_ID_mod", model_b, WITH_ID_MODEL_FEATURES),
    ]:
        probs = model.predict_proba(ev_main[cols])[:, 1]
        for thr in SENSITIVITY_THRESHOLDS:
            pred = (probs >= thr).astype(int)
            r, _ = _run_eval_row(
                name, "no_id_c_scaled", thr, y_main, pred, ev_main, test_meta, test_true
            )
            sens_rows.append(r)

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 180)
    primary_df = pd.DataFrame(rows)
    sens_df = pd.DataFrame(sens_rows)

    print("\nPrimary One-Shot TEST Results (locked t=0.80, guardrail min_density=0.60):")
    print(primary_df.to_string(index=False))

    print("\nPre-registered Sensitivity Check (no_id_c_scaled, NOT used for tuning):")
    print(sens_df.to_string(index=False))

    # Collision stress check on held-out test negatives (Run B)
    print("\nTest Collision Stress Check (RunB, all neg soc_sec_id_sim=1.0):")
    for key in ("no_id_c_scaled", "no_id_c20"):
        ev_df = feat_sets[key]
        negs = ev_df.loc[ev_df["label"] == 0].copy()
        orig_p = model_b.predict_proba(negs[WITH_ID_MODEL_FEATURES])[:, 1]
        negs["soc_sec_id_sim"] = 1.0
        coll_p = model_b.predict_proba(negs[WITH_ID_MODEL_FEATURES])[:, 1]
        for thr in (0.50, 0.80, 0.90):
            orig_fp = int((orig_p >= thr).sum())
            flipped = int(((orig_p < thr) & (coll_p >= thr)).sum())
            print(f"  {key} t={thr:.2f}: orig_FP={orig_fp} | flipped={flipped}/{len(negs)} ({100.0*flipped/len(negs):.2f}%)")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    primary_df.to_csv(results_dir / "final_test_primary.csv", index=False)
    sens_df.to_csv(results_dir / "final_test_sensitivity.csv", index=False)
    print(f"\nSaved results to {results_dir / 'final_test_primary.csv'} and final_test_sensitivity.csv")


if __name__ == "__main__":
    main()