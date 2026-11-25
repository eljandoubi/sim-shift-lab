"""Classify a failed episode from its contact, height and displacement traces."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

LABELS = (
    "never_touched",
    "pushed_away",
    "touched_not_lifted",
    "lifted_then_dropped",
    "timeout_with_cube_low",
)

LIFT_MARGIN = 0.005  # meters above the resting height that count as off the table
PUSH_DISTANCE = 0.05  # horizontal displacement that counts as pushed away


@dataclass(frozen=True)
class Trace:
    """Per-step records of one episode: gripper-cube contact, cube rise and cube displacement."""

    touched: np.ndarray
    cube_rise: np.ndarray
    cube_offset: np.ndarray


def classify_failure(trace: Trace) -> str:
    """Name the first matching description of a failed episode.

    never_touched: the gripper never contacted the cube.
    lifted_then_dropped: the cube left the table and was back on it at the end.
    timeout_with_cube_low: the cube left the table, stayed up, and never reached the success height.
    pushed_away: contact without a lift, and the cube slid far from its start.
    touched_not_lifted: contact without a lift, the cube stayed near its start.
    """
    if len(trace.touched) == 0:
        raise ValueError("an episode has at least one step")
    if not np.any(trace.touched):
        return "never_touched"
    if np.max(trace.cube_rise) >= LIFT_MARGIN:
        if trace.cube_rise[-1] < LIFT_MARGIN:
            return "lifted_then_dropped"
        return "timeout_with_cube_low"
    if np.max(trace.cube_offset) >= PUSH_DISTANCE:
        return "pushed_away"
    return "touched_not_lifted"


def count_labels(labels: Iterable[str]) -> dict[str, int]:
    counts = Counter(labels)
    unknown = set(counts) - set(LABELS)
    if unknown:
        raise ValueError(f"unknown failure labels: {sorted(unknown)}")
    return {label: counts.get(label, 0) for label in LABELS}
