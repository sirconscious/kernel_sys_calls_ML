"""Python mirror of the daemon's per-thread alert rule, used for evaluation."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AlertRule:
    threshold: float      # on the raw linear score (logit)
    k: int = 2            # alert when at least k ...
    m: int = 4            # ... of the last m windows score above threshold


def stream_alerts(scores: list[float], rule: AlertRule, partial: bool) -> bool:
    """Whether a thread whose window scores are `scores` raises at least one alert.

    `partial` is True when the thread was shorter than one window: the daemon then
    scores a single partial window at exit and alerts if it alone is over threshold.
    """
    if partial:
        return bool(scores) and scores[0] > rule.threshold
    recent: list[bool] = []
    for s in scores:
        recent.append(s > rule.threshold)
        recent = recent[-rule.m:]
        if sum(recent) >= rule.k:
            return True
    return False
