"""
credit_risk — an end-to-end retail credit-risk modelling toolkit.

Pipeline
--------
1. :mod:`credit_risk.data`      – generate / load a retail loan portfolio
2. :mod:`credit_risk.woe`       – Weight-of-Evidence binning + Information Value
3. :mod:`credit_risk.scorecard` – Logistic-Regression PD scorecard with points scaling
4. :mod:`credit_risk.gbm`       – XGBoost challenger model
5. :mod:`credit_risk.metrics`   – KS, Gini, AUROC, PSI + diagnostic plots
6. :mod:`credit_risk.ecl`       – IFRS 9 three-stage Expected Credit Loss engine

The orchestration lives in :mod:`credit_risk.pipeline`; thin runnable wrappers
are in ``scripts/`` and the interactive dashboard in ``app/dashboard.py``.
"""

__version__ = "1.0.0"
__author__ = "Chenxi Zhao"

__all__ = ["__version__", "__author__"]
