"""Generate the synthetic loan portfolio and write it to data/loan_portfolio.csv."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk import config
from credit_risk.data import generate_portfolio


def main() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_portfolio()
    df.to_csv(config.PORTFOLIO_CSV, index=False)
    print(f"Wrote {len(df):,} loans -> {config.PORTFOLIO_CSV}")
    print(f"Default rate: {df['default'].mean():.1%}")
    print(f"90+ dpd (impaired): {(df['days_past_due'] >= 90).mean():.1%}")


if __name__ == "__main__":
    main()
