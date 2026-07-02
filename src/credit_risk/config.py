"""Project-wide paths and modelling constants — one place to tune everything."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

PORTFOLIO_CSV = DATA_DIR / "loan_portfolio.csv"
METRICS_JSON = REPORTS_DIR / "metrics.json"
SCORECARD_CSV = REPORTS_DIR / "scorecard.csv"
ECL_CSV = REPORTS_DIR / "ecl_results.csv"
FEATURES_JSON = MODELS_DIR / "features.json"

# Filenames we recognise as a Lending Club export dropped into data/.
LENDING_CLUB_CANDIDATES = [
    "lending_club_loan_two.csv",        # Kaggle "lending-club-dataset" (cleaned, 27 cols)
    "accepted_2007_to_2018Q4.csv.gz",   # Kaggle "wordsforthewise/lending-club" (raw, ~2 GB)
    "accepted_2007_to_2018q4.csv",
    "lending_club.csv",
    "loan.csv",
]

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Feature groups (used by the WoE encoder and the models)
# ---------------------------------------------------------------------------
TARGET = "default"


@dataclass(frozen=True)
class FeatureSpec:
    """The columns a fitted pipeline expects, in one place."""

    numeric: list[str]
    categorical: list[str]
    target: str = TARGET

    @property
    def model_features(self) -> list[str]:
        return self.numeric + self.categorical

    def to_dict(self) -> dict:
        return {"numeric": self.numeric, "categorical": self.categorical, "target": self.target}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSpec":
        return cls(numeric=list(d["numeric"]), categorical=list(d["categorical"]),
                   target=d.get("target", TARGET))


# Synthetic portfolio schema (the canonical, fully-featured set).
SYNTHETIC_SPEC = FeatureSpec(
    numeric=[
        "age", "annual_income", "employment_length", "loan_amount", "loan_term",
        "interest_rate", "dti", "revolving_utilization", "num_delinquencies_2yr",
        "credit_history_length", "num_open_accounts",
    ],
    categorical=["home_ownership", "purpose"],
)

# Lending Club exposes the same core drivers (minus borrower age) plus a set of
# richer *origination-time* predictors — most importantly the FICO score and
# LendingClub's own sub-grade. Post-origination fields (payments, recoveries,
# outstanding principal) are deliberately EXCLUDED to avoid target leakage.
LENDING_CLUB_SPEC = FeatureSpec(
    numeric=[
        "annual_income", "employment_length", "loan_amount", "loan_term",
        "interest_rate", "dti", "revolving_utilization", "num_delinquencies_2yr",
        "credit_history_length", "num_open_accounts",
        # richer origination-time predictors
        "fico", "installment", "mort_acc", "pub_rec", "pub_rec_bankruptcies", "total_acc",
    ],
    categorical=["home_ownership", "purpose", "sub_grade", "verification_status", "application_type"],
)

# Backwards-compatible module-level defaults (synthetic).
NUMERIC_FEATURES = SYNTHETIC_SPEC.numeric
CATEGORICAL_FEATURES = SYNTHETIC_SPEC.categorical
MODEL_FEATURES = SYNTHETIC_SPEC.model_features


# ---------------------------------------------------------------------------
# Scorecard scaling (industry-standard points-to-double-odds convention)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScorecardScaling:
    base_score: int = 600      # score aligned to base_odds
    base_odds: float = 50.0    # good:bad odds at base_score
    pdo: int = 20              # Points to Double the Odds


# ---------------------------------------------------------------------------
# IFRS 9 Expected Credit Loss parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ECLParams:
    """Assumptions for the three-stage ECL model."""

    lgd_base: float = 0.45              # baseline Loss Given Default
    sicr_pd_multiple: float = 2.0       # Stage 2 if PD grew >= this x since origination
    sicr_pd_floor: float = 0.05         # ...but only once 12m PD clears this floor
    sicr_pd_absolute: float = 0.20      # ...or if 12m PD exceeds this in absolute terms
    low_credit_risk_pd: float = 0.02    # low-credit-risk exemption -> stays Stage 1
    dpd_stage2: int = 30                # 30-89 days past due -> Stage 2 backstop
    dpd_stage3: int = 90                # 90+ days past due  -> Stage 3 (credit-impaired)
    macro_pd_multiplier: float = 1.0    # scenario stress applied to all PDs
    # Rating grades by score band (label, lower_score_inclusive)
    rating_bands: tuple = field(
        default=(
            ("AAA", 720),
            ("AA", 680),
            ("A", 640),
            ("BBB", 600),
            ("BB", 560),
            ("B", 520),
            ("C", 0),
        )
    )


DEFAULT_SCALING = ScorecardScaling()
DEFAULT_ECL = ECLParams()
