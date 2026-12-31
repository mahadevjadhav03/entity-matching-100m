# Entity Resolution at 100M Scale — Design & Experiment Log

> **Status:** Final (verified via clean clone, Dec 31, 2026; 10k OOD stress test added).
> **Evidence Policy:** Measured results are populated strictly from reproducible runs. Unbenchmarked designs, extrapolations, and next steps are explicitly labeled **Proposed**.

## 1. Problem Statement & Constraints
- **Goal:** Identify duplicate entities across 100M noisy records without exhaustive pairwise comparisons, minimizing false matches.
- **Deliverables:** `DESIGN.md`, reproducible experiments on a smaller dataset, AI chat history (`ai_history/`).
- **Local Experiment Environment:** HP 15s (AMD Ryzen 7, 16 GB RAM, 512 GB storage), Windows. Experiments ran on Python 3.14.6 (`.venv-1`).

## 2. Evaluation Strategy & Gates
- **Dataset:** `Febrl3` via `recordlinkage`: 5,000 records, 2,000 entities (2,000 `org`, 3,000 `dup-*`), 6,538 true pairs, verified against `load_febrl3(return_links=True)` with 0 mismatches and 0 self-pairs.
- **Cluster sizes (size: entities):** 1: 835, 2: 368, 3: 256, 4: 212, 5: 161, 6: 168.
- **Split:** Entity-disjoint 60/20/20, stratified by cluster size, `seed=42` (no shared entity cluster across splits).

| Split | Entities | Records | True pairs | Positive rate |
|---|---|---|---|---|
| train | 1,200 | 3,001 (60.02%) | 3,927 (60.06%) | 0.0872% |
| val | 400 | 1,001 (20.02%) | 1,311 (20.05%) | 0.2619% |
| test | 400 | 998 (19.96%) | 1,300 (19.88%) | 0.2613% |

- **Blocking Gate Metrics:** Pair Completeness (recall ceiling), Reduction Ratio, Pairs Quality, and max block size (`max_blk`, reported for individual keys below; `p95` was also checked during EDA).
- **Matching Metrics:** Precision, Recall, F0.5 (prioritizing precision to minimize false matches).
- **Ablation:** Run experiments both **with** and **without** `soc_sec_id`.
- **Blocking gate:** Pair Completeness >= 98% and <= 20 candidate pairs per record, without `soc_sec_id`.

## 3. Data EDA & Cleaning Decisions
- Raw columns preserved untouched; normalized columns stored separately.

All findings below are from `train` only (3,001 rows, 1,200 entities, 3,927 true pairs).

- **Structural hygiene:** 0 blanks, fake nulls, non-strings, leading/trailing spaces or uppercase characters. `postcode` (4 digits), non-null `date_of_birth` (8 digits) and `soc_sec_id` (7 digits) have uniform length and no non-digit characters.
- **Missingness:** `address_2` 12.93%, `street_number` 4.80%, `address_1` 3.30%, `given_name` 3.00%, `date_of_birth` 2.70%, `surname` 1.83%, `state` 1.50%, `suburb` 1.37%, `postcode` and `soc_sec_id` 0.00%.
- **Noisy values:** `state` has 28 unique non-null values (8 valid AU states and 20 typo variants such as `nws`, `vci`, `qls`; 44 rows, ~1.47%). `date_of_birth` has 26 invalid calendar dates (~0.89% of non-null), e.g. `19551192`, `19160017`, `19741923`, likely digit errors.
- **Address artifacts:** missing spaces (`pridhamstreet`), split tokens (`currin ga`), abbreviations (`brentwood vlge`).
- **Name swaps:** 152 true pairs (~3.87%) have exact `given_name` / `surname` swaps.

**Exact-match rate on true pairs**

| Field | org-dup (n=1,801) | dup-dup (n=2,126) |
|---|---|---|
| given_name | 68.0% | 47.1% |
| surname | 66.0% | 45.3% |
| street_number | 80.0% | 66.0% |
| address_1 | 60.4% | 37.3% |
| address_2 | 49.1% | 26.2% |
| suburb | 72.7% | 53.2% |
| postcode | 84.1% | 71.4% |
| state | 94.4% | 90.1% |
| date_of_birth | 90.3% | 83.0% |
| soc_sec_id | 90.2% | 80.7% |

**`soc_sec_id` audit**
- 153 of 1,200 entities (12.75%) have mutated IDs. Exact match holds on 3,339 / 3,927 true pairs (85.03%).
- 0 cross-entity collisions in `train`, but the ID has only 7 digits (max 10M values), so collisions are unavoidable at 100M scale.

**Edit distance on differing true pairs (bimodal)**
- `soc_sec_id` (n=588): distance 1–2: 307 (52.2%, e.g. `3871397` vs `3871937`), 3–4: 16, 5–7: 265 (45.1%, near-complete replacement).
- `date_of_birth` (n=382): distance 1–2: 132 (34.6%), 3: 23, 4–6: 227 (59.4%).
- **Implication:** an exact mismatch on `soc_sec_id` or `date_of_birth` must not be a hard rejection rule.

### Phase 3 cleaning decisions (`src/clean.py`, verified on `train`)
- **Lossless design:** all 10 raw columns remain untouched (equality assertions); 16 derived columns added: `*_norm` for 5 text and 3 ID fields, `address_1_compact`, `address_2_compact`, `state_norm`, `state_valid_only`, `state_is_invalid_typo`, `dob_norm`, `dob_is_valid`, `name_sorted`.
- **Typos and invalid dates preserved:** `state_norm` keeps all 44 typo rows (no guessed corrections); `dob_norm` retains the 26 invalid calendar dates alongside `dob_is_valid` (2,894 / 2,920 valid).
- **Space-free addresses:** `address_1_compact` and `address_2_compact` are separate from spaced `*_norm` columns and never concatenated with `street_number`.
- **Punctuation scan:** only `-` (`given_name`), `'` and `-` (`surname`, `address_1`, `suburb`), and `&`, `'`, `(`, `)`, `-` (`address_2`). Left intact; stripping is **Proposed** only if error analysis shows misses.
- **DOB sentinel check:** valid years span 1900-1999; most frequent DOB is `19070923` (12 rows). No obvious sentinel dates.
- **Guarded `name_sorted`:** populated only when both normalized names are non-null (2,859 / 3,001 rows).

| Key | True pairs | False pairs | Pairs quality | Max block |
|---|---|---|---|---|
| ordered name | 1,368 | 49 | 96.54% | 6 |
| `name_sorted` | 1,520 | 54 | 96.57% | 6 |

`name_sorted` recovers 152 more true pairs for 5 more false pairs. It is used only as an auxiliary key/feature because of higher collision risk at 100M scale.

## 4. Blocking Strategy & Gate Verification

- **Gate target (without `soc_sec_id`):** Pair Completeness (PC) >= 98% and <= 20 unique undirected candidate pairs per record. Checked on `train`, confirmed on `val`.
- **Individual exact keys (`train`):**
  - `dob_norm`: 3,542 cand (1.18/rec), 86.35% PC, 95.74% PQ, max_blk=12
  - `name_sorted`: 1,574 cand (0.52/rec), 38.71% PC, 96.57% PQ, max_blk=6
  - `postcode_norm`: 7,249 cand (2.42/rec), 77.21% PC, 41.83% PQ, max_blk=23
  - `soc_sec_id_norm`: 3,339 cand (1.11/rec), 85.03% PC, 100.00% PQ, max_blk=6 (valid identifier feature, not leakage, but unrealistically clean in synthetic `Febrl3`)

| Split | Strategy | Trigram cap | Candidates | pairs/rec | True found | PC % | PQ % | RR % | ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| train | `exact_no_id` | - | 8,266 | 2.75 | 3,844 | 97.89 | 46.50 | 99.8164 | 50.2 |
| train | `sn_w5` | - | 29,721 | 9.90 | 3,854 | 98.14 | 12.97 | 99.3398 | 63.1 |
| train | `exact_no_id+tri` (min_shared=1) | 20 | 64,557 | 21.51 | 3,926 | 99.97 | 6.08 | 98.5659 | - |
| train | `exact_no_id+tri2` (min_shared=2) | 20 | 16,887 | 5.63 | 3,920 | 99.82 | 23.21 | 99.6249 | 144.1 |
| train | `exact_no_id+tri2` | 50 | 49,737 | 16.57 | 3,926 | 99.97 | 7.89 | 98.8951 | - |
| train | `exact_no_id+tri2` | 100 | 96,109 | 32.03 | 3,926 | 99.97 | 4.08 | 97.8650 | - |
| train | `exact_with_id+tri2` | 20 | 16,893 | 5.63 | 3,926 | 99.97 | 23.24 | 99.6247 | 153.1 |
| train | `sn_w5+tri2` | 20 | 37,635 | 12.54 | 3,906 | 99.47 | 10.38 | 99.1639 | 206.6 |
| val | `exact_no_id` | - | 1,677 | 1.68 | 1,290 | 98.40 | 76.92 | 99.6649 | 24.1 |
| val | `sn_w5` | - | 9,644 | 9.63 | 1,296 | 98.86 | 13.44 | 98.0731 | 28.3 |
| val | `exact_no_id+tri2` | 20 | 6,475 | 6.47 | 1,310 | 99.92 | 20.23 | 98.7063 | 58.2 |
| val | `exact_no_id+tri2` | 7 | 2,197 | 2.19 | 1,307 | 99.69 | 59.49 | 99.5610 | 46.2 |
| val | `exact_with_id+tri2` | 20 | 6,476 | 6.47 | 1,311 | 100.00 | 20.24 | 98.7061 | 63.5 |
| val | `exact_with_id+tri2` | 7 | 2,201 | 2.20 | 1,311 | 100.00 | 59.56 | 99.5602 | - |
| val | `sn_w5+tri2` | 20 | 13,848 | 13.83 | 1,309 | 99.85 | 9.45 | 97.2332 | 63.3 |
| val | `sn_w5+tri2` | 7 | 10,067 | 10.06 | 1,307 | 99.69 | 12.98 | 97.9886 | 49.0 |

- **Observations:**
  - Frequency capping skipped common substrings (`ree`: 1,127, `eet`: 1,124, `tre`: 1,116, `str`: 1,066; `ell`: 204, `son`: 193, `cha`: 143, `har`: 135, `ley`: 115).
  - `min_shared=2` cut candidates by ~73.8% (64,557 to 16,887) while keeping 99.82% PC.
  - On `val`, cap 7 cut candidates by ~66.1% vs cap 20 and raised PQ from 20.23% to 59.49%. The 3-pair recall difference is too small to be conclusive.
  - Raw inverted-index scan amplification was ~7.7x for the `train` trigram pass (92,968 raw hits to 12,054 kept pairs).
  - All 7 true pairs missed on `train` were `dup-dup` (6 shared exact `soc_sec_id_norm`; `rec-178-dup-1`/`dup-3` differ by a single-digit substitution, `9967942`/`9967952`). For `rec-980-dup-3`/`dup-4`: 0 shared name trigrams, and 7 of 8 shared address trigrams exceeded cap 20, leaving one (below `min_shared=2`).
- **Locked choice (small-scale `Febrl3` experiments only):** `exact_no_id+tri2` with ~0.67% DF cap (20 on `train`, 7 on `val`/`test`).
- **100M limitations (Proposed direction, untested):** a relative 0.67% cap means ~670,000 records in one trigram block (~224.4 billion pairs), while a small absolute cap would skip informative trigrams and likely lose recall. Single-field exact blocks grow quadratically. Sorted neighbourhood is linear in candidates but a window of 5 can miss duplicates among many identical sort keys. Proposed replacements: compound keys and/or MinHash LSH with skew-aware sub-blocking.

## 5. Pairwise Features, Baseline & 3-Way `soc_sec_id` Ablation

- **Environment:** `Python 3.14.6 (.venv-1)`; `train`/`val` entity overlap = 0.
- **Features (`src/features.py`):** 19 no-ID features (`given_name_jw`, `surname_jw`, `name_swapped_flag`, `street_num_exact`, `address_1_jw`, `address_2_jw`, `suburb_jw`, `postcode_sim`, `state_sim`, `dob_sim`, 8 `*_missing` flags, `n_fields_compared`) plus `soc_sec_id_sim` for Runs B/C. Record IDs excluded by assertion. Damerau-Levenshtein on digit fields.
- **Model:** unweighted `StandardScaler + LogisticRegression(max_iter=1000)`, trained on `train` candidates (cap 20; 16,887 pairs, 23.21% positive for Runs A/B). Primary metric: end-to-end F0.5.
- **Runs:** A = no-ID blocking and model; B = no-ID blocking, ID in model; C = ID in blocking and model.

**Validation, `t=0.50` (1,311 true pairs)**

| Run | Eval set | PR-AUC | TP | FP | FN cand | FN blk | Prec % | E2E rec % | E2E F0.5 % | E2E F1 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline no-ID (>=3 of 4 exact) | c7 | - | 816 | 0 | 491 | 4 | 100.00 | 62.24 | 89.18 | 76.73 |
| baseline with ID | c7 | - | 1,236 | 0 | 75 | 0 | 100.00 | 94.28 | 98.80 | 97.06 |
| Run A | c7 | 1.0 | 1,306 | 0 | 1 | 4 | 100.00 | 99.62 | 99.92 | 99.81 |
| Run A | c20 | 1.0 | 1,309 | 0 | 1 | 1 | 100.00 | 99.85 | 99.97 | 99.92 |
| Run B | c7 | 1.0 | 1,307 | 0 | 0 | 4 | 100.00 | 99.69 | 99.94 | 99.85 |
| Run B | c20 | 1.0 | 1,310 | 0 | 0 | 1 | 100.00 | 99.92 | 99.98 | 99.96 |
| Run C | c7 | 1.0 | 1,311 | 0 | 0 | 0 | 100.00 | 100.00 | 100.00 | 100.00 |
| Run C | c20 | 1.0 | 1,311 | 0 | 0 | 0 | 100.00 | 100.00 | 100.00 | 100.00 |

- **Weights:** core similarity weights are positive (`suburb_jw` +2.748, `dob_sim` +2.608 in Run A; `soc_sec_id_sim` +2.061 is third largest in Run B). `name_swapped_flag` is negative (-0.454 A, -0.255 B): the loose 0.05 margin fires on ~25.7% of `train` non-matches vs ~10.7% of matches. `n_fields_compared` (-1.222 A, -0.877 B) and positive `*_missing` weights reflect collinearity (`n_fields_compared` = 9 minus the 8 missing flags; `postcode` had 0.00% missingness in `train`).
- **A vs B audit (`val` c20):** both correct 6,474, only B correct 1, only A correct 0, both wrong 0. The one Run A miss (`rec-1667-dup-0`/`dup-1`) differed in address, suburb, postcode, street number and DOB (0.0162 in A, 0.5622 in B via matching ID). Run A highest non-match 0.1433, p99 non-match 0.0056, p01 match 0.9884.
- **Counterfactual ID collision test (all negatives given `soc_sec_id_sim=1.0`):** c7: 8/890 (0.90%) flipped at `t=0.50`, 0 at 0.90. c20: 19/5,165 (0.37%) at 0.50, 0 at 0.90. Example: `rec-1193-dup-1`/`rec-669-dup-0` went from 0.1105 to 0.8732.
- **Caveat:** `Febrl3` is synthetic with few lookalikes and small negative pools, so 0 FP and PR-AUC 1.0 do not certify real-world precision. `t=0.90` stopped collision flips on `val` (not on `test`, see Section 6) but loses some noisy true pairs. Rewritten IDs on true pairs (14.97% of `train` true pairs differ) are a recall risk for Run B.

## 6. Threshold, Clustering & One-Shot Held-Out Test

- **Threshold locked before touching `test`:** `t=0.80`, which matched `t=0.50` cluster recall on `val` (1,309/1,311 at c7, 1,311/1,311 at c20) with a wider margin. For `Febrl3` only. The **Proposed** ID corroboration guardrail in Section 8 was not applied in these runs.
- **Chaining demo (`val` c20, Run B, `t=0.50`):** one injected collision edge (score 0.8732) created 20 false merges (1 direct, 19 indirect), raised max cluster size from 6 to 9 (density 0.472) and lowered cluster F0.5 from 100.00 to 98.79. Cutting the weakest edge where density < 0.60 restored 100.00. **Failure modes:** a false edge that outscores a noisy true edge survives the cut; one record attached to a 5-clique (density 0.733) evades the threshold.

**Test (998 records, 1,300 true pairs, cap 7, `t=0.80`, `min_density=0.60`)**

Blocking: no-ID cap 7: 2,208 candidates, 1,292 true (99.38% PC, 58.51% PQ, 99.5562% RR); no-ID cap 20: 6,393, 1,299 true (99.92% PC); with-ID cap 7: 2,216, 1,300 true (100% PC).

| Run | Eval set | Pair TP | Pair FP | FN cand | FN blk | Pair recall % | Pair F0.5 % | Cluster TP | Cluster FP | Indirect helpful | Cluster F0.5 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline no-ID | no-ID c7 | 710 | 0 | 582 | 8 | 54.62 | 85.75 | 827 | 0 | 117 | 89.74 |
| baseline with ID | ID c7 | 1,223 | 0 | 77 | 0 | 94.08 | 98.76 | 1,260 | 0 | 37 | 99.37 |
| Run A | no-ID c7 | 1,282 | 0 | 10 | 8 | 98.62 | 99.72 | 1,296 | 0 | 14 | 99.94 |
| Run A | no-ID c20 | 1,289 | 0 | 10 | 1 | 99.15 | 99.83 | 1,300 | 0 | 11 | 100.00 |
| Run B | no-ID c7 | 1,289 | 0 | 3 | 8 | 99.15 | 99.83 | 1,296 | 0 | 7 | 99.94 |
| Run B | no-ID c20 | 1,296 | 0 | 3 | 1 | 99.69 | 99.94 | 1,300 | 0 | 4 | 100.00 |
| Run C | ID c7 | 1,297 | 0 | 3 | 0 | 99.77 | 99.95 | 1,300 | 0 | 3 | 100.00 |

- Pair precision was 100%, with 0 harmful indirect pairs, 0 impure clusters and max cluster size 6 in every row. The density guardrail cut no edges.
- **Sensitivity (not used for tuning; no-ID c7):** `t=0.50` and `0.90` for Runs A and B all gave 0 FP and 1,296 cluster TP. Pair TP: A 1,287 / 1,281; B 1,290 / 1,287.
- **Error audit:** Run A missed 10 pairs (9 `dup-dup`, 1 `org-dup`); 4 had name swaps, consistent with the negative swap weight; 9 shared an exact ID. Run B missed 3; `rec-1493-dup-1/2` was caught by A but not B (0.3796) because the ID was rewritten, and `rec-532-dup-1/4` fell from 0.7294 (A) to 0.1012 (B).
- **Collision test on `test` (Run B):** c7 (916 negatives): 15 flips at 0.50, 2 at 0.80, 2 at 0.90. c20 (5,094): 33, 8, 4. Raising the threshold did not eliminate flips.

## 7. Scale & Skew Benchmark (10k / 100k / 1M)

- **Method (`src/scale_bench.py`):** pair counts were computed analytically from block-size histograms, so large blocks were never materialized. `rss_mb`/`peak_mb` are Windows working-set counters.
- **Scope:** the full pipeline was **not** run end to end at 100k/1M, and **recall was not measured** in `scale_bench.py`. (A separate end-to-end ~10k OOD stress test with recall is reported in Section 7B.) Blocking pair counts are analytical; downstream throughput was measured on smaller inputs. Full results, including 10k, are in `results/scale_blocking.csv`, `scale_stages.csv` and `scale_projected.csv`.
- **Synthetic assumptions (not from real 100M data):** `given`=2,000 (Zipf 0.85), `surname`=20,000 (0.80), `postcode`=1,000 (0.70), `dob`=36,525 (2% sentinel). Guardrails: `abs_cap`=500, `sn_w`=5, `max_mat_pairs`=500,000, `max_ram_mb`=8,192. 1M skewed top shares: surname 3.16%, given+surname 0.21%, postcode 4.19%, sentinel DOB 2.01%.

| N | Dist | Strategy | blk_ms | max_blk | Pairs | pairs/rec | cap500 drop % | SN overflow % | rss_mb | Status |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 100k | uniform | exact postcode | 1.1 | 135 | 5,001,933 | 50.02 | 0.00 | - | 168.3 | STOP_PAIR_BUDGET |
| 100k | skewed | exact surname | 1.3 | 3,207 | 11,466,302 | 114.66 | 11.34 | - | 168.9 | STOP, WARN_CAP500_DROP |
| 100k | skewed | exact postcode | 0.8 | 4,198 | 26,096,290 | 260.96 | 23.00 | - | 168.9 | STOP, WARN_CAP500_DROP |
| 100k | skewed | exact dob | 1.4 | 1,982 | 2,094,514 | 20.95 | 1.98 | - | 168.9 | STOP_PAIR_BUDGET |
| 100k | skewed | surname+dob | 2.9 | 61 | 4,946 | 0.05 | 0.00 | - | 171.2 | OK |
| 100k | skewed | SN surname w5 | 17.3 | 3,207 | 399,990 | 4.00 | - | 67.54 | 168.1 | WARN_SN_OVF |
| 1M | uniform | exact surname | - | 79 | 24,997,882 | 25.00 | - | - | - | STOP_PAIR_BUDGET |
| 1M | uniform | surname+postcode | 32.4 | 4 | 24,991 | 0.02 | 0.00 | - | 209.2 | OK |
| 1M | uniform | surname+dob | 32.4 | 2 | 647 | 0.00 | 0.00 | - | 209.4 | OK |
| 1M | skewed | exact surname | 8.5 | 31,564 | 1,130,372,900 | 1,130.37 | 30.19 | - | 211.6 | STOP, WARN_CAP500_DROP |
| 1M | skewed | exact postcode | 5.1 | 41,877 | 2,612,591,783 | 2,612.59 | 81.72 | - | 211.6 | STOP, WARN_CAP500_DROP |
| 1M | skewed | exact dob | 10.2 | 20,116 | 215,462,032 | 215.46 | 2.01 | - | 211.6 | STOP_PAIR_BUDGET |
| 1M | skewed | given+surname | 29.9 | 2,139 | 10,633,295 | 10.63 | 0.99 | - | 216.9 | STOP_PAIR_BUDGET |
| 1M | skewed | surname+postcode | 31.5 | 1,307 | 5,963,313 | 5.96 | 0.42 | - | 217.0 | STOP_PAIR_BUDGET |
| 1M | skewed | surname+dob | 31.9 | 589 | 455,089 | 0.46 | 0.06 | - | 219.0 | OK |
| 1M | skewed | SN surname w5 | 260.0 | 31,564 | 3,999,990 | 4.00 | - | 99.96 | 200.2 | STOP, WARN_SN_OVF |
| 1M | skewed | SN surname+postcode w5 | 324.3 | 1,307 | 3,999,990 | 4.00 | - | 17.91 | 210.8 | STOP, WARN_SN_OVF |

**Measured single-threaded throughput**
- `clean_records`: 3,001 rows in 131.5 ms (22,815 records/s).
- `build_pair_features`: 16,887 pairs in 1,809.5 ms (9,332 pairs/s with `tracemalloc`; ~18.3k without).
- LogReg `predict_proba`: 100,000 x 19 in 7.2 ms (~13.86M pairs/s).
- Union-Find: 10k edges 15.0 ms (197.3 MB), 100k 219.4 ms (216.0 MB), 500k 1,722.0 ms (290.3 MB).

**Conclusions**
- Skew multiplies candidates at 1M: exact surname ~45x (25.0M to 1.13B; int32 pair IDs alone 8,624 MiB; ~33.6 h of feature extraction at 9.3k/s), given+surname ~855x, surname+postcode ~239x, surname+dob ~703x.
- `abs_cap=500` would drop 81.72% of records on skewed exact postcode and 30.19% on surname, a serious recall risk.
- SN surname+postcode had 0.00% window overflow on uniform data but 17.91% on skewed data. Overflow indicates recall risk; it is not a recall measurement.
- At 100M, assuming the same shares and independence between surname and sentinel DOB, one (top surname, sentinel DOB) cell holds ~63.5k rows (~2.0B pairs).

### 7B. End-to-End ~10k Out-of-Distribution Stress Test (`src/eval_synthetic_10k.py`)

- **Setup:** Frozen `Febrl3`-trained models (`t=0.80`, `min_density=0.60`, no retraining) evaluated on a fresh **10,065-record** synthetic dataset (4,050 entities, 13,048 true pairs) containing common-name/postcode Zipf skew, 1% sentinel DOB, **202 household lookalike entity pairs** (same surname + full address, different given name/DOB/SSN), **81 cross-entity `soc_sec_id` collision entity pairs**, **321 address-move duplicates**, and **775 mutated-SSN duplicates**. *(Synthetic rates are explicit test assumptions, not real-world 100M distributions.)*
- **Blocking (`tri_cap=20`, ~0.20% DF at 10k):** `exact_no_id+tri2`: 134,584 candidates (13.37/rec), 12,602 true (**96.58% PC**, 9.36% PQ, 99.7343% RR); `exact_with_id+tri2`: 135,326 candidates (13.45/rec), 12,950 true (**99.25% PC**, 9.57% PQ, 99.7328% RR).
- **Results (`results/synthetic_10k_eval.csv`):**

| Run | Pair TP | Pair FP | Prec % | E2E Rec % | Pair F0.5 % | Cl TP | Cl FP | Impure | Harm ind | Max sz | Cl F0.5 % | FP (HH / Coll / Oth) | Guardrail cuts -> Cl FP (F0.5 %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `baseline_no_id` | 7,114 | 0 | 100.00 | 54.52 | 85.70 | 7,979 | 0 | 0 | 0 | 6 | 88.73 | 0 / 0 / 0 | 0 -> 0 (88.73) |
| `baseline_with_id` | 11,880 | 394 | 96.79 | 91.05 | 95.58 | 12,371 | 424 | 81 | 30 | 11 | 96.31 | 0 / 394 / 0 | 0 -> 424 (96.31) |
| `RunA_noID` | 11,760 | 1,109 | 91.38 | 90.13 | 91.13 | 11,984 | 1,558 | 218 | 449 | 16 | 89.15 | 1,068 / 0 / 41 | 13 -> 1,405 (89.96) |
| `RunB_ID_mod` | 12,311 | 1,028 | 92.29 | 94.35 | 92.70 | 12,656 | 1,335 | 203 | 307 | 12 | 91.69 | 1,024 / 0 / 4 | 4 -> 1,305 (91.85) |
| `RunC_ID_blk+mod` | 12,569 | 1,028 | 92.44 | 96.33 | 93.19 | 12,793 | 1,351 | 203 | 323 | 12 | 91.87 | 1,024 / 0 / 4 | 4 -> 1,321 (92.02) |

- **Hard-slice pair recall & runtime:**
  - `addr_move_pair_rec` (1,114 pairs): `RunA` 125 (11.2%), `RunB` 677 (60.8%), `RunC` 709 (63.6%).
  - `mutated_ssn_pair_rec` (2,449 pairs, includes edit-distance 1–2 typos): `RunA` 88.0%, `RunB` 90.9%, `RunC` 91.1%.
  - Stage timings: `fit_febrl3` 1,925.6 ms, `gen_10k` 1,160.4 ms, `clean_10k` 139.5 ms, `block_10k` 719.4 ms, `features_10k` 5,363.0 ms, `score_cluster` 19,463.4 ms (`RSS=306.5 MB`, `Peak RSS=520.6 MB`).
- **Takeaways:**
  - **Why `Febrl3` `0 FP` does not generalize:** without household lookalikes in training, LogReg over-trusted shared address + surname, producing 1,024–1,068 household FPs (96.3–99.6% of all ML FPs). `baseline_with_id` outperformed ML on cluster F0.5 (96.31%) here, yet all 394 of its FPs came from SSN collisions.
  - **`soc_sec_id` trade-off confirmed:** adding ID raised address-move recall by ~50 pp (11.2% to 60.8–63.6%) with 0 collision FPs in Runs B/C (other fields disagreed strongly enough to stay below `t=0.80`), while exact-ID rules broke on every injected collision entity pair (81 impure clusters).
  - **Density guardrail limit confirmed:** `min_density=0.60` cut only 4–13 edges because merged household clusters were internally dense, leaving 1,305–1,405 false cluster merges. Preventing household merges requires negative training examples and explicit given-name/DOB conflict penalties (**Proposed**).

## 8. Proposed 100M Architecture, Base-Rate Projections & Limitations

*All 100M design items are **Proposed, untested at 100M**.*

1. **Ingestion and cleaning (Parquet with Spark or DuckDB):** normalize once; flag sentinel values before blocking. ~1.2 CPU-hours at the measured rate (~1.6 min on 64 workers at ~70% efficiency).
2. **Multi-pass skew-aware blocking:** compound keys, MinHash LSH on name/address shingles, and frequency-aware salting or sub-blocking instead of a blind cap. Target ~4-20 candidates per record (400M-2B pairs).
3. **Batched features and scoring:** feature computation dominates. Stream in partitioned shards with compiled string distances. Illustrative linear projection at ~18.3k pairs/s: 400M pairs is ~6.1 h single-threaded (~8 min on 64 workers at ~70%); 2B pairs is ~30.4 h single-threaded (~41 min on 64 workers at ~70%). LogReg takes ~29 s for 400M (~2.4 min for 2B). Raw int32 pair IDs alone need ~3.2 GB / ~3.0 GiB (400M) to ~16 GB / ~14.9 GiB (2B).
4. **Two-tier decision with ID guardrail:** auto-merge above `t_high`, review the middle band; an ID match needs name or DOB agreement. Set thresholds from a stratified audit of real 100M candidates.
5. **Distributed clustering:** integer-ID connected components, with monitoring for cluster size, bridge edges, field contradictions and a quarantine queue.

**Illustrative precision decay,** `Precision = R / (R + r x FPR)`, with Run A test recall R = 0.9862. `test` had 0 FP, so the rule of three gives approximate 95% upper bounds on FPR of 0.33% (916 negatives) and 0.0589% (`3/5,094`). These are not measured 100M error rates.

| Candidate positive rate | r (neg:pos) | Precision at FPR 0.0589% | Precision at FPR 0.20% |
|---|---:|---:|---:|
| 58.5% | 0.71 | 99.96% | 99.86% |
| 20.3% | 3.92 | 99.77% | 99.21% |
| 5% | 19 | 98.88% | 96.29% |
| 1% | 99 | 94.42% | 83.28% |
| 0.1% | 999 | 62.63% | 33.05% |

At 2B pairs, even a 0.05% FPR gives ~1M false merges.

**Limitations**
- **Synthetic data gap:** `Febrl3` lacks real household/twin lookalikes, address moves, and cross-entity ID collisions; the separate 10k OOD stress test (Section 7B) confirmed how sharply precision drops when those are introduced.
- **Base rate:** true pairs grow roughly linearly with records, possible pairs quadratically. Positive rate over all pairs is 0.0872% (`train`), ~0.261% (`val`/`test`), ~0.0523% (all 5,000 rows) and, illustratively, ~0.0000026% at 100M (assuming `Febrl3`'s cluster-size distribution: ~130.8M true pairs out of ~5 x 10^15 possible pairs).
- **Environment:** setup began on Python 3.12 (`.venv`); experiments ran on Python 3.14.6 (`.venv-1`).
- **Skipped (time-boxed):** LightGBM, group permutation importance, positive ID corruption sweep.
- **Feature weakness:** the loose 0.05 margin in `name_swapped_flag`; tightening it is a next step, not tuned on `test`.

## 9. Decision Log
| Phase | Decision | Evidence / Reason | Status |
|---|---|---|---|
| Setup | Started on Python 3.12 `.venv`; experiments ran on 3.14.6 `.venv-1` | All packages ran; environment recorded | Done |
| Scope | Keep LightGBM optional | Prioritize clean baseline, LogReg, FP audit, and skewed scale test within deadline | Locked |
| Phase 1 | Entity-disjoint 60/20/20 split, stratified by cluster size (`seed=42`) | Prevent entity leakage; assertions and official-link check passed | Done |
| EDA | Run experiments with and without `soc_sec_id` | Strong but mutable field (85.03% exact match on true pairs) | Locked |
| EDA | No hard rejection on `soc_sec_id` / `date_of_birth` mismatch | Similarity features used instead of exact filters | Done |
| EDA | Do not use exact `state` as a hard blocking filter | 20 typo variants in `train`; not used as a blocking key | Done |
| Cleaning | Keep raw columns; no guessed `state` or DOB corrections; flag invalid values | Lossless, verified by assertions | Done |
| Cleaning | `name_sorted` as auxiliary key/feature only | +152 true, +5 false pairs on `train` | Done |
| Blocking | `exact_no_id+tri2`, ~0.67% DF cap | Passed gate on `train` and `val` | Locked (Febrl3 only) |
| Phase 5 | 3-way LogReg ablation, error audit, ID collision stress test | Baseline lift, weight check, swap-flag weakness, collision flips | Done |
| Threshold | `t=0.80`, locked on `val` before `test` | Same cluster recall as 0.50, wider margin | Done |
| Clustering | Connected components, `min_density=0.60` guardrail | Fixed injected bridge; known failure modes | Done |
| Scale | Analytical pair counts for 10k/100k/1M | Avoid materializing hot blocks | Done |
| OOD Stress | End-to-end ~10k synthetic test with household/collision/move noise | Validated real-world failure modes (Section 7B) | Done |
| 100M design | ID corroboration guardrail and compound-key / LSH / skew-aware architecture | Collisions, hot blocks, base-rate precision decay | Proposed |