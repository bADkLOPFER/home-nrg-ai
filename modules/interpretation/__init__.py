"""AI interpretation of validated daily, weekly, and room-response features."""

from typing import Any

__all__ = [
    "DailyFeatures",
    "InterpretationReport",
    "LlamaServerClient",
    "LlamaServerUnavailable",
    "WeeklyFeatures",
    "build_daily_prompts",
    "build_prompts",
    "build_room_response_prompts",
    "interpret_daily_features",
    "interpret_room_response_features",
    "interpret_weekly_features",
    "load_system_description",
    "run_daily_interpretation",
    "run_interpretation",
    "run_room_response_interpretation",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from modules.interpretation import interpretation

    return getattr(interpretation, name)