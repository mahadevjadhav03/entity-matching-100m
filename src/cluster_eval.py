"""Threshold sweep, connected-components clustering, and chaining audit (val only)."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from src.features import NO_ID_MODEL_FEATURES, WITH_ID_MODEL_FEATURES
from src.load_data import load_dataset_with_splits
from src.train import compute_metrics, f_beta, fit_logreg, load_experiment_sets

THRESHOLDS = (0.50, 0.70, 0.80, 0.90, 0.95)


def connected_components(edges: list[tuple[str, str]]) -> list[list[str]]:
    """Find connected components (size >= 2) using iterative Union-Find."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for u, v in edges:
        if u not in parent:
            parent[u] = u
        if v not in parent:
            parent[v] = v
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv

    groups: dict[str, list[str]] = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)
    return [sorted(members) for members in groups.values()]


def _canon(u: str, v: str) -> tuple[str, str]:
    return (u, v) if u < v else (v, u)


def evaluate_clustering(
    edges: list[tuple[str, str]],
    meta: pd.DataFrame,
    split_true_total: int,
) -> dict[str, float | int]:
    """Compute implied all-pairs metrics and chaining diagnostics on clusters."""
    edge_set = {_canon(u, v) for u, v in edges}
    entity_map = meta["entity_id"].to_dict()
    comps = connected_components(list(edge_set))

    tp = fp = 0
    helpful_indirect = harmful_indirect = 0
    impure_clusters = low_density_clusters = 0
    max_size = 1

    for comp in comps:
        k = len(comp)
        if k > max_size:
            max_size = k
        if k < 2:
            continue

        if len({entity_map[r] for r in comp}) > 1:
            impure_clusters += 1

        edges_in = 0
        for u, v in combinations(comp, 2):
            direct = (u, v) in edge_set
            if direct:
                edges_in += 1
            if entity_map[u] == entity_map[v]:
                tp += 1
                if not direct:
                    helpful_indirect += 1
            else:
                fp += 1
                if not direct:
                    harmful_indirect += 1

        if k >= 3:
            density = edges_in / (k * (k - 1) / 2.0)
            if density < 0.50:
                low_density_clusters += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / split_true_total if split_true_total else 0.0
    return {
        "max_sz": max_size,
        "impure": impure_clusters,
        "low_d": low_density_clusters,
        "cl_tp": tp,
        "cl_fp": fp,
        "help_ind": helpful_indirect,
        "harm_ind": harmful_indirect,
        "cl_prec%": round(100.0 * prec, 2),
        "cl_rec%": round(100.0 * rec, 2),
        "cl_f05%": round(100.0 * f_beta(prec, rec, 0.5), 2),
    }


def cut_weakest_edge_if_sparse(
    weighted_edges: dict[tuple[str, str], float],
    min_density: float = 0.60,
) -> tuple[dict[tuple[str, str], float], list[tuple[str, str, float]]]:
    """Simple guardrail: drop the weakest edge in any cluster (size >= 3) below min_density."""
    kept = dict(weighted_edges)
    dropped: list[tuple[str, str, float]] = []

    comps = connected_components(list(kept.keys()))
    for comp in comps:
        k = len(comp)
        if k < 3:
            continue
        comp_edges = [(u, v) for u, v in combinations(comp, 2) if (u, v) in kept]
        density = len(comp_edges) / (k * (k - 1) / 2.0)
        if density < min_density and comp_edges:
            weakest = min(comp_edges, key=lambda e: kept[e])
            score = kept.pop(weakest)
            dropped.append((weakest[0], weakest[1], round(score, 4)))
    return kept, dropped


def main() -> None:
    _, meta = load_dataset_with_splits()
    val_meta = meta.loc[meta["split"] == "val"]
    sets = load_experiment_sets()

    tr_no, _ = sets["train_no_id_c20"]
    model_a = fit_logreg(tr_no, NO_ID_MODEL_FEATURES)
    model_b = fit_logreg(tr_no, WITH_ID_MODEL_FEATURES)

    # Precompute probabilities once
    probs_map: dict[tuple[str, str], np.ndarray] = {}
    for eval_key in ("val_no_id_c7", "val_no_id_c20"):
        ev_df = sets[eval_key][0]
        probs_map[("RunA", eval_key)] = model_a.predict_proba(ev_df[NO_ID_MODEL_FEATURES])[:, 1]
        probs_map[("RunB", eval_key)] = model_b.predict_proba(ev_df[WITH_ID_MODEL_FEATURES])[:, 1]

    rows = []
    for run_name in ("RunA", "RunB"):
        for eval_key in ("val_no_id_c7", "val_no_id_c20"):
            ev_df, ev_true = sets[eval_key]
            y_true = ev_df["label"].to_numpy()
            probs = probs_map[(run_name, eval_key)]

            for thr in THRESHOLDS:
                y_pred = (probs >= thr).astype(int)
                pm = compute_metrics(y_true, y_pred, ev_true)

                pos_idx = np.where(y_pred == 1)[0]
                edges = [
                    (str(ev_df.iloc[i]["id_a"]), str(ev_df.iloc[i]["id_b"]))
                    for i in pos_idx
                ]
                cm = evaluate_clustering(edges, val_meta, ev_true)

                rows.append(
                    {
                        "run": run_name,
                        "eval": eval_key.replace("val_no_id_", ""),
                        "thr": thr,
                        "p_tp": pm["tp"],
                        "p_fp": pm["fp"],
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
                )

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print("Threshold Sweep + Connected Components Audit (val only, test untouched)\n")
    print(pd.DataFrame(rows).to_string(index=False))

    # Show exact true pairs dropped at t=0.90 on val_no_id_c20
    ev20 = sets["val_no_id_c20"][0]
    y20 = ev20["label"].to_numpy()
    print("\nTrue candidate pairs dropped at t=0.90 (val_no_id_c20):")
    for run_name in ("RunA", "RunB"):
        probs = probs_map[(run_name, "val_no_id_c20")]
        lost = np.where((y20 == 1) & (probs < 0.90))[0]
        print(f"  {run_name}: {len(lost)} pairs")
        for i in lost:
            r = ev20.iloc[i]
            print(f"    {r['id_a']} <-> {r['id_b']} [{r['pair_kind']}] prob={probs[i]:.4f}")

    # Controlled 1-false-edge chaining demo using Step 8C collision pair
    print("\nControlled Chaining Demo (RunB, val_no_id_c20, t=0.50 + 1 collision edge):")
    probs_b = probs_map[("RunB", "val_no_id_c20")]
    weighted: dict[tuple[str, str], float] = {}
    for i in np.where(probs_b >= 0.50)[0]:
        a, b = str(ev20.iloc[i]["id_a"]), str(ev20.iloc[i]["id_b"])
        weighted[_canon(a, b)] = float(probs_b[i])

    # Inject collision edge from audit_errors.py (counterfactual score ~0.8732)
    fake_edge = _canon("rec-1193-dup-1", "rec-669-dup-0")
    match_row = ev20[(ev20["id_a"] == fake_edge[0]) & (ev20["id_b"] == fake_edge[1])]
    if len(match_row) == 1:
        inj_df = match_row.copy()
        inj_df["soc_sec_id_sim"] = 1.0
        inj_prob = float(model_b.predict_proba(inj_df[WITH_ID_MODEL_FEATURES])[0, 1])
        weighted[fake_edge] = inj_prob
        before = evaluate_clustering(list(weighted.keys()), val_meta, sets["val_no_id_c20"][1])
        print(f"  Injected {fake_edge[0]} <-> {fake_edge[1]} (prob_coll={inj_prob:.4f})")
        print("  Before guardrail:", before)

        # Compute density of the merged component directly
        for comp in connected_components(list(weighted.keys())):
            if fake_edge[0] in comp:
                k = len(comp)
                n_e = sum(1 for u, v in combinations(comp, 2) if (u, v) in weighted)
                print(f"  Merged cluster size={k}, edges={n_e}, density={n_e / (k*(k-1)/2):.3f}")

        kept, dropped = cut_weakest_edge_if_sparse(weighted, min_density=0.60)
        after = evaluate_clustering(list(kept.keys()), val_meta, sets["val_no_id_c20"][1])
        print("  Guardrail dropped (min_density=0.60):", dropped)
        print("  After guardrail :", after)
    else:
        print(f"  Collision pair {fake_edge} not found in val_no_id_c20.")


if __name__ == "__main__":
    main()