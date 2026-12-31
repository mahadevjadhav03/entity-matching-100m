# Entity Matching: Finding Duplicate Records Without All-Pairs Comparison

A take-home solution for entity resolution at 100M scale. Experiments run on the synthetic `Febrl3` dataset (5,000 records, 2,000 entities). The 100M design is proposed and untested.

Full design, experiments and limitations: [DESIGN.md](DESIGN.md)

## Pipeline

Cleaning, blocking (exact keys plus trigrams), pairwise features, logistic regression, thresholding, connected-components clustering, and a separate scale and skew benchmark.

## Setup

Experiments ran on Python 3.14.6, Windows (PowerShell).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Run from the repository root, in this order:

```powershell
python -m src.load_data
python -m src.blocking
python -m src.features
python -m src.train
python -m src.audit_errors
python -m src.cluster_eval
python -m src.final_test
python -m src.scale_bench
```

Timings and memory figures vary between machines.

## Headline Results (held-out test, 1,300 true pairs, threshold 0.80)

| Method (no `soc_sec_id` in blocking) | Pairs found directly | After clustering | False positives |
|---|---:|---:|---:|
| Rule baseline, no ID | 710 | 827 | 0 |
| Logistic regression, no ID | 1,282 | 1,296 | 0 |
| Logistic regression, with ID feature | 1,289 | 1,296 | 0 |

## Limitations

- The data is synthetic and small, so zero false positives does not show production precision.
- The full pipeline was not run at 10k to 1M, and recall was not measured at those sizes.
- The 100M architecture is proposed and has not been tested.

## AI Assistance

This project was built with help from AI assistants (Gemini and Claude). Chat history is in [ai_history/](ai_history/).
