"""Baseline rules and 3-way Logistic Regression experiments on Febrl3."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.blocking import build_candidate_pairs
from src.clean import clean_records
from src.features import (
    NO_ID_MODEL_FEATURES,
    WITH_ID_MODEL_FEATURES,
    build_pair_features,
)
from src.load_data import DEFAULT_SEED, load_dataset_with_splits


def total_true_pairs(meta: pd.DataFrame) -> int:
    """Count all true duplicate pairs in a split, including pairs missed by blocking."""
    return int(meta.groupby("entity_id").size().apply(lambda k: k * (k - 1) // 2).sum())


def f_beta(precision: float, recall: float, beta: float) -> float:
    denom = (beta**2) * precision + recall
    if denom == 0.0:
        return 0.0
    return (1.0 + beta**2) * precision * recall / denom


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, split_true_total: int
) -> dict[str, float | int]:
    """Compute precision, candidate/end-to-end recall, F0.5, and F1 (no accuracy)."""
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn_cand = int(((y_true == 1) & (y_pred == 0)).sum())
    fn_blk = int(split_true_total - y_true.sum())

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    cand_rec = tp / (tp + fn_cand) if (tp + fn_cand) else 0.0
    e2e_rec = tp / split_true_total if split_true_total else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn_cand": fn_cand,
        "fn_blk": fn_blk,
        "prec%": round(100.0 * prec, 2),
        "cand_rec%": round(100.0 * cand_rec, 2),
        "e2e_rec%": round(100.0 * e2e_rec, 2),
        "e2e_f05%": round(100.0 * f_beta(prec, e2e_rec, 0.5), 2),
        "e2e_f1%": round(100.0 * f_beta(prec, e2e_rec, 1.0), 2),
    }


def rule_baseline_pred(feat_df: pd.DataFrame, with_id: bool = False) -> np.ndarray:
    """Match if >= 3 of 4 core fields agree exactly (or exact ID when with_id=True)."""
    agree = (
        feat_df["base_name_exact"]
        + feat_df["base_dob_exact"]
        + feat_df["base_postcode_exact"]
        + feat_df["base_addr1_exact"]
    )
    pred = agree >= 3
    if with_id:
        pred = pred | (feat_df["base_soc_id_exact"] == 1.0)
    return pred.astype(int).to_numpy()


def fit_logreg(train_df: pd.DataFrame, feature_cols: list[str]) -> Pipeline:
    """Fit an unweighted standardized Logistic Regression classifier."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=DEFAULT_SEED)),
        ]
    )
    pipe.fit(train_df[feature_cols], train_df["label"].to_numpy())
    return pipe


def load_experiment_sets() -> dict[str, tuple[pd.DataFrame, int]]:
    """Build train and val candidate feature tables (test split stays untouched)."""
    raw_df, meta = load_dataset_with_splits()
    train_clean = clean_records(raw_df.loc[meta["split"] == "train"])
    train_meta = meta.loc[meta["split"] == "train"]
    val_clean = clean_records(raw_df.loc[meta["split"] == "val"])
    val_meta = meta.loc[meta["split"] == "val"]

    train_true = total_true_pairs(train_meta)
    val_true = total_true_pairs(val_meta)

    specs = {
        "train_no_id_c20": (train_clean, train_meta, "exact_no_id+tri2", 20, train_true),
        "train_with_id_c20": (train_clean, train_meta, "exact_with_id+tri2", 20, train_true),
        "val_no_id_c7": (val_clean, val_meta, "exact_no_id+tri2", 7, val_true),
        "val_no_id_c20": (val_clean, val_meta, "exact_no_id+tri2", 20, val_true),
        "val_with_id_c7": (val_clean, val_meta, "exact_with_id+tri2", 7, val_true),
        "val_with_id_c20": (val_clean, val_meta, "exact_with_id+tri2", 20, val_true),
    }

    sets: dict[str, tuple[pd.DataFrame, int]] = {}
    for name, (cdf, cmeta, strat, cap, true_total) in specs.items():
        pairs = build_candidate_pairs(cdf, strat, tri_cap=cap)
        feats = build_pair_features(cdf, pairs, cmeta)
        sets[name] = (feats, true_total)
    return sets


def weight_table(pipe: Pipeline, feature_cols: list[str]) -> pd.DataFrame:
    clf = pipe.named_steps["clf"]
    df = pd.DataFrame({"feature": feature_cols, "coef": clf.coef_[0]})
    df["coef"] = df["coef"].round(3)
    return df.sort_values("coef", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    sets = load_experiment_sets()
    tr_no, _ = sets["train_no_id_c20"]
    tr_id, _ = sets["train_with_id_c20"]

    model_a = fit_logreg(tr_no, NO_ID_MODEL_FEATURES)
    model_b = fit_logreg(tr_no, WITH_ID_MODEL_FEATURES)
    model_c = fit_logreg(tr_id, WITH_ID_MODEL_FEATURES)

    rows = []
    # Baselines on val c7 and c20
    for eval_key, with_id, label in [
        ("val_no_id_c7", False, "baseline_no_id"),
        ("val_no_id_c20", False, "baseline_no_id"),
        ("val_with_id_c7", True, "baseline_with_id"),
        ("val_with_id_c20", True, "baseline_with_id"),
    ]:
        ev_df, ev_true = sets[eval_key]
        pred = rule_baseline_pred(ev_df, with_id=with_id)
        rows.append(
            {
                "run": label,
                "eval_set": eval_key,
                "pr_auc": None,
                **compute_metrics(ev_df["label"].to_numpy(), pred, ev_true),
            }
        )

    # 3 LogReg runs at default threshold t=0.50
    for run_name, model, feat_cols, eval_keys in [
        ("RunA_noID_blk+mod", model_a, NO_ID_MODEL_FEATURES, ("val_no_id_c7", "val_no_id_c20")),
        ("RunB_noID_blk+ID_mod", model_b, WITH_ID_MODEL_FEATURES, ("val_no_id_c7", "val_no_id_c20")),
        ("RunC_ID_blk+ID_mod", model_c, WITH_ID_MODEL_FEATURES, ("val_with_id_c7", "val_with_id_c20")),
    ]:
        for eval_key in eval_keys:
            ev_df, ev_true = sets[eval_key]
            y_true = ev_df["label"].to_numpy()
            probs = model.predict_proba(ev_df[feat_cols])[:, 1]
            pred = (probs >= 0.5).astype(int)
            rows.append(
                {
                    "run": run_name,
                    "eval_set": eval_key,
                    "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
                    **compute_metrics(y_true, pred, ev_true),
                }
            )

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print("Baseline & 3-Run Logistic Regression on val (t=0.50, test untouched)\n")
    print(pd.DataFrame(rows).to_string(index=False))

    print(f"\nRun A (no-ID) intercept: {model_a.named_steps['clf'].intercept_[0]:.3f}")
    print(weight_table(model_a, NO_ID_MODEL_FEATURES).to_string(index=False))

    print(f"\nRun B (with-ID) intercept: {model_b.named_steps['clf'].intercept_[0]:.3f}")
    print(weight_table(model_b, WITH_ID_MODEL_FEATURES).to_string(index=False))