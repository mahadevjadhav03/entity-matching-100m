# Entity Matching: Finding Duplicate Records Without All-Pairs Comparison

A take-home solution for entity resolution designed with a 100M-record target in mind. Experiments run on the synthetic `Febrl3` dataset (5,000 records, 2,000 entities, entity-disjoint 60/20/20 split), plus a harder ~10k out-of-distribution synthetic stress test. The 100M production architecture is **proposed and untested**.

Full design, ablation tables, error audits, and limitations: [DESIGN.md](DESIGN.md)

## Pipeline Overview

```text
  Febrl3 Experiment Path (5,000 records, entity-disjoint 60/20/20)
  ─────────────────────────────────────────────────────────────────
  [Raw Data] ─► [Clean] ─► [Blocking] ─► [Pairwise Features] ─► [LogReg]
     load         lossless    exact keys    19 no-ID (+1 ID)     Run A / B / C
                  flags       + trigrams    JW / DL / missing    t = 0.80 (locked)
                                                                      │
                                                                      ▼
  [Held-Out Test] ◄─ [Chaining Guardrail] ◄─ [Connected Components] ◄─┘
    one-shot eval      min_density = 0.60      Union-Find clustering

  Additional Stress & Scale Checks
  ────────────────────────────────
  [10k OOD Synthetic Test] ─► household lookalikes + SSN collisions + address moves
  [10k / 100k / 1M Scale]  ─► Uniform vs Skewed analytical pair histograms + stop points
```

## Uniform vs Skewed Scale Benchmark (1M Records, Analytical Pairs)

At `N = 1,000,000`, realistic skew (common surnames, postcodes, and a 2% sentinel DOB) explodes candidate pairs compared to uniform data—even on compound keys:

```text
  Strategy               Dist       Candidate Pairs        Scale (log10)
  ──────────────────────────────────────────────────────────────────────────────────
  exact:surname          uniform         24,997,882   ███████████████
                         skewed       1,130,372,900   ███████████████████  (~45x)

  exact:given+surname    uniform             12,429   ████████
                         skewed          10,633,295   ██████████████       (~855x)

  exact:surname+postcode uniform             24,991   █████████
                         skewed           5,963,313   █████████████        (~239x)

  exact:surname+dob      uniform                647   █████
                         skewed             455,089   ███████████          (~703x)
```

*(Single-key `exact:postcode` skewed hits `2.61B` pairs and `exact:dob` skewed hits `215.5M` pairs. Full tables and assumptions are in [DESIGN.md Section 7](DESIGN.md) and `results/scale_blocking.csv`.)*

## Setup

Experiments ran on Python 3.14.6, Windows (PowerShell).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Run from the repository root, in this order (`src/clean.py` is imported automatically by downstream modules):

```powershell
python -m src.load_data
python -m src.blocking
python -m src.features
python -m src.train
python -m src.audit_errors
python -m src.cluster_eval
python -m src.final_test
python -m src.scale_bench
python -m src.eval_synthetic_10k
```

Timings and memory figures vary between machines.

## Headline Results

**Held-out `Febrl3` `test` (1,300 true pairs, `cap=7`, `t=0.80`)**

| Method (no `soc_sec_id` in blocking) | Pairs Found Directly | After Clustering | False Positives | Pair F0.5 % | Cluster F0.5 % |
|---|---:|---:|---:|---:|---:|
| Rule baseline, no ID (`>=3/4` exact) | 710 | 827 | 0 | 85.75 | 89.74 |
| Logistic regression, no ID (Run A) | 1,282 | 1,296 | 0 | 99.72 | 99.94 |
| Logistic regression, with ID (Run B) | 1,289 | 1,296 | 0 | 99.83 | 99.94 |

* **ID collision risk (`Febrl3` `test`):** Injecting identical `soc_sec_id` onto held-out `test` negatives still flipped `2/916` (`c7`) and `4/5,094` (`c20`) non-matches into false positives for Run B even at `t = 0.90`.
* **10k OOD stress test (`10,065` records, `13,048` true pairs, frozen models at `t=0.80`):** Adding household lookalikes, SSN collisions, and address moves dropped ML cluster F0.5 to `89.15%` (Run A, `1,558` cluster FPs) and `91.69%` (Run B, `1,335` cluster FPs), with `96–99.6%` of ML FPs coming from household lookalikes. `soc_sec_id` lifted address-move recall from `11.2%` to `60.8–63.6%`, while exact-ID rules broke on every injected SSN collision (`394` FPs). See [DESIGN.md Section 7B](DESIGN.md).

## Limitations

- `Febrl3` is synthetic and small (few real-world household/twin lookalikes), so zero false positives on `Febrl3` does not certify production precision.
- The full pipeline was not run end-to-end at `100k` to `1M`, and recall was not measured on `src/scale_bench.py`.
- The `100M` architecture is **proposed** and has not been tested at scale.

## AI Assistance

This project was built with help from AI assistants (Gemini and Claude). Chat history is in [ai_history/](ai_history/).