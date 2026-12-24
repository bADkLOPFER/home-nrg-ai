"""Rolling weekly aggregation over daily mathematical features."""

from typing import Any

__all__ = [
    "aggregate_weekly_features",
    "load_daily_features",
    "run_weekly_aggregation",
    "write_weekly_features",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from modules.weekly_aggregation import aggregation

    return getattr(aggregation, name)