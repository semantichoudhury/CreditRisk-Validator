# CreditRisk Validator — independent extension V1

An original portfolio extension to the developer credit-risk project:
https://github.com/chenxi-bot21/credit-risk-model (retain upstream attribution and MIT license).

This layer is separate from the developer pipeline. It independently validates data and fits two
benchmark models. Its included example is original synthetic data. It also supports the upstream's
generated CSV with an explicitly reviewed feature list. It does **not** silently train on
post-origination fields or pretend that benchmark scores are frozen developer scores.

## Run from the existing repository root

Activate the separate Conda environment, install upstream requirements and then:
```bash
python -m pip install -r requirements_validator.txt
python -m pip check
python -m independent_validation.demo
python -m independent_validation.run --config validator_demo_config.json
python -m unittest discover -s tests -p 'test_independent_validator.py'
python -m streamlit run app/validator_dashboard.py --server.port 8503
```

The demo generator refuses to replace an existing configuration. Reuse the first config when
rerunning. Each validation run creates a new timestamped output directory.
The original code and its dashboard remain unchanged.

## Use the upstream portfolio

Generate the upstream data with `python scripts/generate_data.py`.
Inspect the actual CSV before choosing columns:
```bash
python -m independent_validation.configure --data data/loan_portfolio.csv --inspect-only
python -m independent_validation.configure --data data/loan_portfolio.csv
python -m independent_validation.run --config validator_config.json
```
Enter the exact 0/1 default label and approved origination-time feature names, optional loan ID,
origination date, segments, sensitivity predictors, EAD and LGD (LGD as 0–1 fraction). Leave
the vintage date blank if no meaningful vintage exists. Verify field timing against the upstream
config/data dictionary. Never use target, future payments, recoveries or post-origination loan status.
The date split freezes train/validation/test by dates; random split is explicitly not OOT.
No test-based tuning; keep experiment iterations on development data.

## Developer-model evidence

The first run evaluates independent benchmarks only and creates a frozen split manifest and
developer_predictions_template.csv. To make a true aligned developer comparison:
1. Preserve the same data bytes and split config; use its split_manifest.csv to select training,
validation and final test IDs in the original pipeline. Never use the test partition for fit or tuning.
2. Export the developer champion's held-out probabilities and optionally challenger probabilities
in the template's row_id/target/champion_pd/challenger_pd format. Each test ID exactly once.
Leave optional challenger entirely blank or omit its column. Do not put validator probabilities in
developer columns.
3. Save export outside Git, e.g. independent_validation_data/developer_predictions.csv.
4. Edit validator_config.json: set developer_predictions to that path and developer_provenance to:
```json
{
  "model_version": "actual frozen developer version",
  "upstream_commit": "actual developer commit",
  "label_definition": "document actual default definition",
  "prediction_horizon": "actual matching horizon",
  "data_sha256": "copy from first run summary.json",
  "split_manifest_sha256": "copy from first run summary.json",
  "holdout_not_used_for_fit_or_tuning": true,
  "same_target_horizon": true
}
```
Only attest true conditions. Rerun the same config. Mismatched IDs, labels, hashes, missing/invalid
probabilities or missing attestations stop the run. The code cannot itself verify an external
developer pipeline's training history. Upstream-specific export requires inspecting that pipeline,
which varies by checkout; do not use fabricated predictions. A paired holdout is essential.

## Outputs

Each validation_artifacts/<run_id>/ contains JSON metadata, hashed data and split manifest,
frozen config, data quality/leakage, performance and bootstrap intervals, calibration, segments,
feature/score PSI, vintage results, sensitivity, stress scenarios, permutation importance, findings,
PDF report and human review log. Latest runs appear in the dashboard.

## Scope and limits

All default thresholds and ECL assumptions are illustrative, not employer policy. Synthetic
vintages are simulated; actual historical out-of-time evidence requires genuine historical data.
One-period ECL is not a full IFRS 9 engine. Feature leakage screens cannot prove absence of leakage.
Benchmark model permutation and sensitivity tests do not explain a separate developer model.
Fairness requires suitable lawful group definitions and analysis, not automatic inference.
PDF is a static snapshot of the run, not a signed regulatory opinion. Review events append locally;
this is not access control, a tamper-proof audit system or a formal approval system.
Keep original upstream credit risk engine/validation and its tests intact. No JPMorgan data or code.

## Git hygiene

Before committing, add these local generated paths to your existing .gitignore (do not replace it):

```gitignore
validation_artifacts/
independent_validation_data/
validator_config.json
validator_demo_config.json
```

Commit this source extension and safe documentation. Redact any evidence before sharing;
do not commit loan data, keys, private model outputs, or personal identifiers. Retain upstream LICENSE.

## Optional aggregate API and monitoring handoff

For a completed run, replace RUN_ID with the directory in validation_artifacts/:
```bash
python -m independent_validation.handoff --run validation_artifacts/RUN_ID --output monitoring_handoff.json
python -m independent_validation.handoff --run validation_artifacts/NEW_RUN_ID --compare-with validation_artifacts/OLD_RUN_ID --output version_comparison.csv
```
This compares only like-for-like data and frozen splits. Monitor integration still requires matching
RiskMonitor AI's actual input schema. It intentionally exports aggregate metrics, not borrower rows.

Optional local API:
```bash
python -m pip install -r requirements_validator_api.txt
python -m uvicorn independent_validation.api:app --host 127.0.0.1 --port 8002
```
Visit http://127.0.0.1:8002/docs and /latest. Keep local; this demo has no authentication.

<!-- INTEGRATED-RESULTS-START -->
## Integrated Validation Results

| Model | Test N | AUC | Gini | KS | Brier |
|---|---:|---:|---:|---:|---:|
| Independent Logistic Regression | 2400 | 0.8230 | 0.6460 | 0.5415 | 0.0636 |
| Independent HistGradientBoosting | 2400 | 0.8005 | 0.6010 | 0.4899 | 0.0659 |
| Developer Logistic Scorecard | 2400 | 0.8305 | 0.6611 | 0.5292 | 0.0633 |
| Developer XGBoost | 2400 | 0.8134 | 0.6268 | 0.4916 | 0.0648 |

**Automated recommendation:** CONDITIONAL REVIEW / REMEDIATION REQUIRED

[GitHub Repository](https://github.com/semantichoudhury/CreditRisk-Validator)

[Complete Screenshot Gallery](docs/screenshots/GALLERY.md)
<!-- INTEGRATED-RESULTS-END -->
