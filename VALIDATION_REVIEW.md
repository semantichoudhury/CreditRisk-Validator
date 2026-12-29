# CreditRisk Validator — Independent Model Validation Review

**Prepared by:** Semanti Choudhury

**Purpose:** Personal professional portfolio project

**Validation run:** 20261229T105513677822Z

**Review status:** Draft — requires human review

## 1. Model purpose and intended use

The model estimates credit default probability for a synthetic retail loan portfolio.

The original developer models are a WoE-based logistic credit scorecard and an XGBoost challenger. The independent validation framework assesses discriminatory performance, calibration, stability, model limitations and credit risk sensitivity.

The project is for educational and portfolio purposes and is not approved for production lending decisions.

## 2. Model ownership and version

Original developer repository:
https://github.com/chenxi-bot21/credit-risk-model

Independent validator: Semanti Choudhury

Developer model version: upstream_algorithms_refit_20261229T105350522737Z

Developer source commit: cfd387b7b02d16bff9910b2ef15ee7642380ac69

Validation code commit: cfd387b7b02d16bff9910b2ef15ee7642380ac69

Dataset fingerprint: 10533bf30db75eaaf047ded992980d4d197d8c9529e207ec9099ea742f4a82c6

Frozen split fingerprint: cf441201c1de17812a13ecdc3d008245316268f2568e4386f1e3888f5606cd81

## 3. Data suitability and characteristics

Data source: Upstream synthetic credit risk portfolio; random holdout with vintage segment analysis

Number of observations: 12000

Number of input columns: 18

Dataset partition: {'train': 7200, 'validation': 2400, 'test': 2400}

Split methodology: random

Duplicate observations excluding ID: 0

The data is synthetic and does not establish performance on a real production credit portfolio.

## 4. Target definition and feature suitability

Target: default

The target is a binary default indicator:
0 represents non-default and 1 represents default.

An empirical prediction horizon has not been independently established for this synthetic dataset.

Approved independent benchmark predictors:

annual_income, employment_length, loan_amount, loan_term, dti, revolving_utilization, num_delinquencies_2yr, credit_history_length, num_open_accounts, home_ownership, purpose

Developer predictors:

age, annual_income, employment_length, loan_amount, loan_term, interest_rate, dti, revolving_utilization, num_delinquencies_2yr, credit_history_length, num_open_accounts, home_ownership, purpose

Known post-origination variables:

days_past_due

Feature availability must be consistent with the intended point of prediction. The differences between developer and independent feature sets should be documented.

## 5. Conceptual soundness and methodology

The developer scorecard uses Weight of Evidence transformations and logistic regression. XGBoost provides a nonlinear challenger.

The independent benchmark uses regularized logistic regression and HistGradientBoosting.

All models are assessed on the same frozen final test observations. Training and preprocessing are performed on training observations only.

Differences in feature sets and model complexity limit attribution of performance differences to model algorithm alone.

## 6. Independent performance assessment

| model | n | auc | gini | ks | brier |
| --- | --- | --- | --- | --- | --- |
| validator_logistic | 2400 | 0.8230106401534973 | 0.6460212803069947 | 0.5415314843886273 | 0.06360668297886041 |
| validator_hgb | 2400 | 0.8004814233385662 | 0.6009628466771324 | 0.48986568986568996 | 0.06594266710718462 |
| developer_champion | 2400 | 0.8305436362579219 | 0.6610872725158439 | 0.5291819291819293 | 0.06331317916110278 |
| developer_challenger | 2400 | 0.8133798476655619 | 0.6267596953311239 | 0.4916099773242631 | 0.06484854229702663 |

The validation evaluates the appropriateness of discrimination and probability prediction, rather than selecting a model solely on ROC-AUC.

## 7. Calibration assessment

| model | observed | predicted | calibration_gap | cal_intercept | cal_slope |
| --- | --- | --- | --- | --- | --- |
| validator_logistic | 0.08125 | 0.08325817055983155 | 0.002008170559831546 | -0.13103977041396708 | 0.9460811610128973 |
| validator_hgb | 0.08125 | 0.0726624917466029 | -0.008587508253397103 | -0.35311781597816744 | 0.7492813767906311 |
| developer_champion | 0.08125 | 0.08308804355429421 | 0.0018380435542942053 | -0.08901904110986347 | 0.9675681375275631 |
| developer_challenger | 0.08125 | 0.08090399434055144 | -0.00034600565944856165 | -0.3635541609614823 | 0.8011268264985465 |

Calibration results should be interpreted alongside calibration curves, probability bands and relevant business requirements.

## 8. Model stability and backtesting

| feature | psi | train_missing_pct | test_missing_pct |
| --- | --- | --- | --- |
| annual_income | 0.00580358154877397 | 0.0 | 0.0 |
| employment_length | 0.006544299905709886 | 0.0 | 0.0 |
| loan_amount | 0.004115479659347484 | 0.0 | 0.0 |
| loan_term | 0.004378478105023487 | 0.0 | 0.0 |
| dti | 0.002205677794902841 | 0.0 | 0.0 |
| revolving_utilization | 0.0019141775801366924 | 0.0 | 0.0 |
| num_delinquencies_2yr | 6.498559125623188e-05 | 0.0 | 0.0 |
| credit_history_length | 0.005682630493397419 | 0.0 | 0.0 |
| num_open_accounts | 0.0031234735628030592 | 0.0 | 0.0 |
| home_ownership | 0.00046548126073718847 | 0.0 | 0.0 |
| purpose | 0.004949091182093011 | 0.0 | 0.0 |

A stratified random holdout is not equivalent to genuine historical out-of-time validation. Vintage segment results from synthetic data should be treated as simulated stability evidence.

## 9. Sensitivity and stress testing

Stress probability source: developer_champion

Stress assumptions: EAD: ead; LGD: flat 0.45.

| name | weight | pd_multiplier | lgd_multiplier | ecl | weighted_ecl |
| --- | --- | --- | --- | --- | --- |
| base | 0.5 | 1.0 | 1.0 | 1033163.5409998688 | 516581.7704999344 |
| adverse | 0.3 | 1.3 | 1.125 | 1510037.3497253247 | 453011.2049175974 |
| severe | 0.2 | 1.7 | 1.25 | 2166177.7843781766 | 433235.55687563535 |

Scenario-weighted expected credit loss: 1,402,828.53

This is an illustrative one-period ECL assessment, not an independently certified IFRS 9 lifetime impairment calculation.

## 10. Validation findings and remediation

| finding_id | severity | finding | evidence | remediation |
| --- | --- | --- | --- | --- |
| F001 | Medium | validator_logistic: weak discrimination in predicted_pd_band=(-0.001, 0.05] | n=1308, AUC=0.6434 | Assess representativeness and subgroup performance. |
| F002 | Medium | validator_logistic: weak discrimination in predicted_pd_band=(0.1, 0.2] | n=367, AUC=0.5760 | Assess representativeness and subgroup performance. |
| F003 | Medium | validator_logistic: weak discrimination in predicted_pd_band=(0.2, 0.4] | n=191, AUC=0.6189 | Assess representativeness and subgroup performance. |
| F004 | Medium | validator_logistic: weak discrimination in predicted_pd_band=(0.4, 1.0] | n=63, AUC=0.5335 | Assess representativeness and subgroup performance. |
| F005 | Medium | validator_hgb: weak discrimination in predicted_pd_band=(-0.001, 0.05] | n=1585, AUC=0.6176 | Assess representativeness and subgroup performance. |
| F006 | Medium | validator_hgb: weak discrimination in predicted_pd_band=(0.05, 0.1] | n=336, AUC=0.5542 | Assess representativeness and subgroup performance. |
| F007 | Medium | validator_hgb: weak discrimination in predicted_pd_band=(0.1, 0.2] | n=248, AUC=0.5810 | Assess representativeness and subgroup performance. |
| F008 | Medium | validator_hgb: weak discrimination in predicted_pd_band=(0.2, 0.4] | n=151, AUC=0.5195 | Assess representativeness and subgroup performance. |
| F009 | Medium | validator_hgb: weak discrimination in predicted_pd_band=(0.4, 1.0] | n=80, AUC=0.6157 | Assess representativeness and subgroup performance. |
| F010 | Medium | developer_champion: weak discrimination in predicted_pd_band=(0.05, 0.1] | n=429, AUC=0.5786 | Assess representativeness and subgroup performance. |
| F011 | Medium | developer_champion: weak discrimination in predicted_pd_band=(0.1, 0.2] | n=312, AUC=0.6110 | Assess representativeness and subgroup performance. |
| F012 | Medium | developer_champion: weak discrimination in predicted_pd_band=(0.2, 0.4] | n=195, AUC=0.6091 | Assess representativeness and subgroup performance. |
| F013 | Medium | developer_champion: weak discrimination in predicted_pd_band=(0.4, 1.0] | n=81, AUC=0.5920 | Assess representativeness and subgroup performance. |
| F014 | Medium | developer_challenger: weak discrimination in predicted_pd_band=(0.05, 0.1] | n=389, AUC=0.5380 | Assess representativeness and subgroup performance. |
| F015 | Medium | developer_challenger: weak discrimination in predicted_pd_band=(0.1, 0.2] | n=288, AUC=0.4955 | Assess representativeness and subgroup performance. |
| F016 | Medium | developer_challenger: weak discrimination in predicted_pd_band=(0.2, 0.4] | n=175, AUC=0.4821 | Assess representativeness and subgroup performance. |
| F017 | Medium | developer_challenger: weak discrimination in predicted_pd_band=(0.4, 1.0] | n=89, AUC=0.6388 | Assess representativeness and subgroup performance. |
| F018 | Medium | No time-based holdout assessed | Random stratified split | Obtain origination vintages and a frozen later-period test. |
| F019 | Medium | At least one exposure/loss input is illustrative | Flat configured EAD/LGD used where absent | Validate exposure and severity definitions with suitable data. |
| F020 | Info | Conceptual soundness and manual review remain required | Automated results do not establish regulatory compliance | Complete conceptual review, validate assumptions and obtain independent human review. |

Open or material findings require investigation and documented remediation.

## 11. Model limitations

- The dataset is synthetic rather than a historical production portfolio.
- The target prediction horizon is not empirically verified.
- Historical out-of-time performance is not established.
- Developer and independent models may use different feature sets.
- Automated leakage checks do not replace feature lineage review.
- Age and pricing-related features require suitability and timing review.
- Validation thresholds and stress assumptions are illustrative.
- Segment analysis does not establish demographic fairness.
- The simplified ECL calculation is not a full IFRS 9 framework.

## 12. Independent validation recommendation

Automated validation outcome:

**CONDITIONAL REVIEW / REMEDIATION REQUIRED**

Total findings: 20

High-severity findings: 0

The automated recommendation provides evidence for independent human review. It does not constitute formal model approval.

## 13. Human review checklist

- [x] Verify intended model use.
- [x] Verify developer and benchmark feature timing.
- [x] Review discriminatory performance and confidence intervals.
- [x] Review calibration and stability findings.
- [x] Review stress assumptions and limitations.
- [x] Review high- and medium-severity findings.
- [x] Document remediation recommendations.
- [x] Record final portfolio validation conclusion.

Reviewer: Semanti Choudhury

Final human assessment: Pending completion.

Production approval status: Not applicable — personal portfolio project.
