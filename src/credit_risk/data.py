"""
Synthetic retail-loan portfolio generator.

Using synthetic data keeps the whole project reproducible and offline, while a
*documented* data-generating process (DGP) lets us verify that the models
recover the relationships we planted. Swapping in a real dataset (Lending Club,
Give-Me-Some-Credit, German Credit) only requires replacing
:func:`generate_portfolio` with a loader that returns the same columns.

The DGP encodes standard credit intuition:
  * default risk **rises** with DTI, revolving utilisation, recent
    delinquencies, interest rate and loan-to-income;
  * default risk **falls** with income, employment length and credit history;
  * renters and small-business / "other" loan purposes are riskier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RANDOM_STATE

HOME_OWNERSHIP = ["RENT", "MORTGAGE", "OWN"]
PURPOSES = [
    "debt_consolidation",
    "credit_card",
    "home_improvement",
    "major_purchase",
    "small_business",
    "other",
]

# Additive log-odds effects for categorical levels (credit intuition).
_HOME_RISK = {"RENT": 0.35, "MORTGAGE": -0.10, "OWN": -0.25}
_PURPOSE_RISK = {
    "debt_consolidation": 0.15,
    "credit_card": 0.10,
    "home_improvement": -0.10,
    "major_purchase": 0.00,
    "small_business": 0.45,
    "other": 0.20,
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _solve_intercept(linear: np.ndarray, target_rate: float) -> float:
    """Bisection search for the intercept that yields the desired mean PD."""
    lo, hi = -12.0, 12.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(linear + mid).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def generate_portfolio(
    n: int = 12_000,
    target_default_rate: float = 0.08,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Return a synthetic loan book of *n* accounts.

    Columns include the borrower features, the 12-month ``default`` label, and
    the reporting-date fields needed for IFRS 9 staging (``days_past_due``,
    ``ead``, ``origination_pd``).
    """
    rng = np.random.default_rng(random_state)

    age = np.clip(rng.normal(40, 12, n), 18, 75)
    annual_income = np.clip(np.exp(rng.normal(11.0, 0.5, n)), 15_000, 500_000)
    employment_length = np.clip(rng.gamma(2.0, 3.0, n), 0, 40)
    loan_amount = np.clip(np.exp(rng.normal(9.4, 0.6, n)), 1_000, 50_000)
    loan_term = rng.choice([12, 24, 36, 48, 60], n, p=[0.10, 0.20, 0.35, 0.20, 0.15])
    dti = np.clip(rng.normal(18, 8, n), 0, 45)
    revolving_utilization = np.clip(rng.beta(2.0, 3.0, n) * 1.4, 0, 1.5)
    num_delinquencies_2yr = rng.poisson(0.3, n)
    credit_history_length = np.clip(age - 20 + rng.normal(0, 4, n), 0, 50)
    num_open_accounts = np.clip(rng.poisson(8, n), 1, 40)
    home_ownership = rng.choice(HOME_OWNERSHIP, n, p=[0.45, 0.40, 0.15])
    purpose = rng.choice(PURPOSES, n, p=[0.35, 0.22, 0.12, 0.10, 0.06, 0.15])

    loan_to_income = loan_amount / annual_income

    # Risk-based pricing: interest rate partly reflects a pre-default risk proxy.
    risk_proxy = (
        0.6 * (dti - 18) / 8
        + 0.6 * (revolving_utilization - 0.4)
        + 0.5 * num_delinquencies_2yr
        - 0.4 * (np.log(annual_income) - 11.0) / 0.5
    )
    interest_rate = np.clip(11.0 + 2.2 * risk_proxy + rng.normal(0, 1.5, n), 4.0, 30.0)

    # Latent log-odds of default (excluding the intercept).
    home_risk = np.array([_HOME_RISK[h] for h in home_ownership])
    purpose_risk = np.array([_PURPOSE_RISK[p] for p in purpose])
    linear = (
        0.55 * (dti - 18) / 8
        + 0.70 * (revolving_utilization - 0.4)
        + 0.60 * num_delinquencies_2yr
        + 0.35 * (interest_rate - 11.0) / 2.2
        + 0.60 * (loan_to_income - loan_to_income.mean()) / loan_to_income.std()
        - 0.45 * (np.log(annual_income) - 11.0) / 0.5
        - 0.30 * (employment_length - 6) / 6
        - 0.30 * (credit_history_length - 20) / 10
        + home_risk
        + purpose_risk
        + rng.normal(0, 0.8, n)  # irreducible noise -> realistic, imperfect AUROC
    )

    intercept = _solve_intercept(linear, target_default_rate)
    pd_true = _sigmoid(linear + intercept)
    default = rng.binomial(1, pd_true).astype(int)

    # PD at initial recognition. Only a minority of the book has deteriorated
    # since underwriting; the rest look much as they did at origination. This
    # keeps most exposures in Stage 1, as in a real performing portfolio.
    deteriorated = rng.random(n) < 0.25
    deterioration = rng.gamma(1.5, 0.45, n) * deteriorated
    origination_pd = _sigmoid(linear + intercept - deterioration)

    # Reporting-date delinquency (days past due) drives IFRS 9 staging backstops.
    days_past_due = np.zeros(n, dtype=int)
    impaired = default == 1
    days_past_due[impaired] = rng.choice(
        [90, 120, 150, 180], impaired.sum(), p=[0.45, 0.25, 0.18, 0.12]
    )
    # A minority of still-performing but stressed accounts are 30-89 dpd.
    stressed = (~impaired) & (rng.random(n) < 0.5 * pd_true)
    days_past_due[stressed] = rng.integers(30, 90, stressed.sum())

    # Exposure at default: outstanding balance after partial repayment.
    ead = loan_amount * rng.uniform(0.30, 1.0, n)

    # Origination vintage (year) for out-of-time validation.
    vintage = rng.choice([2015, 2016, 2017, 2018], n, p=[0.20, 0.25, 0.28, 0.27])

    df = pd.DataFrame(
        {
            "age": age.round(0),
            "annual_income": annual_income.round(0),
            "employment_length": employment_length.round(1),
            "loan_amount": loan_amount.round(0),
            "loan_term": loan_term,
            "interest_rate": interest_rate.round(2),
            "dti": dti.round(1),
            "revolving_utilization": revolving_utilization.round(3),
            "num_delinquencies_2yr": num_delinquencies_2yr,
            "credit_history_length": credit_history_length.round(1),
            "num_open_accounts": num_open_accounts,
            "home_ownership": home_ownership,
            "purpose": purpose,
            "days_past_due": days_past_due,
            "ead": ead.round(2),
            "origination_pd": origination_pd.round(6),
            "vintage": vintage,
            "default": default,
        }
    )
    return df


def load_portfolio(path) -> pd.DataFrame:
    """Load a portfolio CSV, restoring categorical dtypes."""
    df = pd.read_csv(path)
    for col in ("home_ownership", "purpose"):
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df
