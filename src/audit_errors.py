"""Error audit, Run A vs Run B disagreement, and soc_sec_id collision stress test."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import NO_ID_MODEL_FEATURES, WITH_ID_MODEL_FEATURES
from src.load_data import load_dataset_with_splits
from src.train import fit_logreg, load_experiment_sets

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


def print_pair_block(
    title: str, df_sub: pd.DataFrame, raw_df: pd.DataFrame, prob_col: str
) -> None:
    print(f"\n=== {title} (n={len(df_sub)}) ===")
    for _, row in df_sub.iterrows():
        a, b = row["id_a"], row["id_b"]
        extra = ""
        if "prob_coll" in row.index:
            extra = f" | prob_coll={row['prob_coll']:.4f}"
        print(
            f"  [{row['pair_kind']}] label={int(row['label'])} "
            f"| prob_a={row['prob_a']:.4f} | prob_b={row['prob_b']:.4f}{extra} "
            f"| n_cmp={int(row['n_fields_compared'])}"
        )
        print(f"    {a}: {raw_df.loc[a, SHOW_COLS].to_dict()}")
        print(f"    {b}: {raw_df.loc[b, SHOW_COLS].to_dict()}")


def summarize_disagreement(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> dict[str, int]:
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    return {
        "both_correct": int((ok_a & ok_b).sum()),
        "only_RunA_correct": int((ok_a & ~ok_b).sum()),
        "only_RunB_correct": int((~ok_a & ok_b).sum()),
        "both_wrong": int((~ok_a & ~ok_b).sum()),
    }


def main() -> None:
    raw_df, _ = load_dataset_with_splits()
    sets = load_experiment_sets()
    tr_no, _ = sets["train_no_id_c20"]

    model_a = fit_logreg(tr_no, NO_ID_MODEL_FEATURES)
    model_b = fit_logreg(tr_no, WITH_ID_MODEL_FEATURES)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    for eval_key in ("val_no_id_c7", "val_no_id_c20"):
        ev_df = sets[eval_key][0].copy()
        y_true = ev_df["label"].to_numpy()

        ev_df["prob_a"] = model_a.predict_proba(ev_df[NO_ID_MODEL_FEATURES])[:, 1]
        ev_df["prob_b"] = model_b.predict_proba(ev_df[WITH_ID_MODEL_FEATURES])[:, 1]
        pred_a = (ev_df["prob_a"].to_numpy() >= 0.5).astype(int)
        pred_b = (ev_df["prob_b"].to_numpy() >= 0.5).astype(int)

        neg_mask = y_true == 0
        pos_mask = y_true == 1

        print(f"\n================ {eval_key} (n={len(ev_df)}, pos={int(pos_mask.sum())}, neg={int(neg_mask.sum())}) ================")
        print("2x2 Disagreement (t=0.50):", summarize_disagreement(y_true, pred_a, pred_b))

        for name, col in (("RunA", "prob_a"), ("RunB", "prob_b")):
            p = ev_df[col].to_numpy()
            ambig = int(((p >= 0.05) & (p <= 0.95)).sum())
            print(
                f"  {name} separation: max_neg={p[neg_mask].max():.4f} | p99_neg={np.quantile(p[neg_mask], 0.99):.4f} "
                f"| min_pos={p[pos_mask].min():.4f} | p01_pos={np.quantile(p[pos_mask], 0.01):.4f} | mid[0.05,0.95]={ambig}"
            )

        # Counterfactual soc_sec_id collision stress test on all hard negatives
        neg_coll = ev_df.loc[neg_mask].copy()
        orig_neg_prob = neg_coll["prob_b"].to_numpy()
        neg_coll["soc_sec_id_sim"] = 1.0
        coll_prob = model_b.predict_proba(neg_coll[WITH_ID_MODEL_FEATURES])[:, 1]
        neg_coll["prob_coll"] = coll_prob

        for thr in (0.50, 0.90):
            orig_fp = int((orig_neg_prob >= thr).sum())
            flipped = int(((orig_neg_prob < thr) & (coll_prob >= thr)).sum())
            pct = 100.0 * flipped / len(neg_coll)
            print(
                f"  Collision stress test (all neg soc_sec_id_sim=1.0, t={thr:.2f}): "
                f"orig_FP={orig_fp} | flipped_to_FP={flipped}/{len(neg_coll)} ({pct:.2f}%)"
            )

        if eval_key == "val_no_id_c20":
            # Save boundary & error rows for DESIGN.md audit
            audit_rows = ev_df[(ev_df["prob_a"] >= 0.05) & (ev_df["prob_a"] <= 0.95) | ((pred_a != y_true) | (pred_b != y_true))].copy()
            audit_path = results_dir / "error_audit_val_c20.csv"
            audit_rows.to_csv(audit_path, index=False)
            print(f"\nSaved {len(audit_rows)} boundary/error rows to {audit_path}")

            # Read actual Run A errors + top near-FPs + lowest matches
            fn_a = ev_df.loc[pos_mask & (pred_a == 0)].sort_values("prob_a")
            print_pair_block("Run A FN errors (val_no_id_c20)", fn_a, raw_df, "prob_a")

            near_fp = ev_df.loc[neg_mask].sort_values("prob_a", ascending=False).head(5)
            print_pair_block("Top 5 highest-scoring non-matches (Run A near-FPs)", near_fp, raw_df, "prob_a")

            low_pos = ev_df.loc[pos_mask].sort_values("prob_a", ascending=True).head(5)
            print_pair_block("Top 5 lowest-scoring true matches (Run A)", low_pos, raw_df, "prob_a")

            flipped_df = neg_coll.loc[(orig_neg_prob < 0.50) & (coll_prob >= 0.50)].sort_values(
                "prob_coll", ascending=False
            ).head(3)
            print_pair_block("Top 3 collision-flipped false matches (Run B, t=0.50)", flipped_df, raw_df, "prob_coll")


if __name__ == "__main__":
    main()