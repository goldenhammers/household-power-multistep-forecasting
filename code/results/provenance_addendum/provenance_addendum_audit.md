# Provenance Addendum Audit

- addendum rows: 30
- per_run_results.csv rows with blank manifest_sha256: 30
- finding: `per_run_results.csv` has an empty `manifest_sha256` column because of a summary-field propagation omission.
- impact: this omission does not affect frozen test MSE/MAE values or their mean/std statistics.
- mitigation: the formal test outputs already preserve the full audit chain, and this addendum copies the required provenance fields without modifying any existing formal summary file.
- cross-check: `model_type`, `horizon`, `seed`, and `checkpoint_sha256` match `per_run_results.csv` one-to-one for all 30 runs.
