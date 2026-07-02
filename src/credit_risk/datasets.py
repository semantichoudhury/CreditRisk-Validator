"""
Resolve which portfolio to model.

Priority: a real Lending Club export in ``data/`` (if present) → the cached
synthetic CSV → a freshly generated synthetic portfolio. Scripts and the
dashboard both call :func:`resolve_dataset`, so the choice is made in one place.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import config
from .data import generate_portfolio, load_portfolio
from .lendingclub import find_lending_club_file, load_lending_club


@dataclass
class DatasetBundle:
    df: pd.DataFrame
    spec: config.FeatureSpec
    name: str
    source_file: str | None = None


def resolve_dataset(prefer_real: bool = True, sample_size: int | None = 150_000) -> DatasetBundle:
    """Return the portfolio to train on, preferring real data when available."""
    lc_file = find_lending_club_file(config.DATA_DIR) if prefer_real else None
    if lc_file is not None:
        df = load_lending_club(lc_file, sample_size=sample_size)
        return DatasetBundle(df, config.LENDING_CLUB_SPEC, "Lending Club", str(lc_file))

    if config.PORTFOLIO_CSV.exists():
        return DatasetBundle(load_portfolio(config.PORTFOLIO_CSV), config.SYNTHETIC_SPEC, "Synthetic",
                             str(config.PORTFOLIO_CSV))

    return DatasetBundle(generate_portfolio(), config.SYNTHETIC_SPEC, "Synthetic (generated)")
