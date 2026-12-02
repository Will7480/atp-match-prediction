"""Explicit, process-local year scope for the authorized frozen-model test.

Default development callers retain the original 2023 boundary. The evaluator
opens 2024/2025 feature construction only inside the context below. Temporal
feature windows and model parameters are unchanged.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_LAST_SEASON = ContextVar("last_feature_season", default=2023)

def last_feature_season():
    return _LAST_SEASON.get()

def permitted_market_years():
    return tuple(range(2021, last_feature_season() + 1))

@contextmanager
def frozen_final_evaluation():
    """User authorized evaluation of frozen R5 and opening correction on 2026-12-01."""
    token = _LAST_SEASON.set(2025)
    try:
        yield
    finally:
        _LAST_SEASON.reset(token)
