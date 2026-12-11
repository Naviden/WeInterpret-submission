"""Confidence intervals, paired tests, multiple-comparison correction, and the
declarative analysis plan experiments read from their config."""
from src.statistics.inference import (
    Interval, bootstrap_ci, correct, paired_test, summarize,
)
from src.statistics.plan import AnalysisPlan

__all__ = ["Interval", "bootstrap_ci", "paired_test", "correct", "summarize",
           "AnalysisPlan"]
