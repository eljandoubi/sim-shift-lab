from __future__ import annotations

import numpy as np
import pytest

from simshift.failure_modes import (
    LABELS,
    LIFT_MARGIN,
    PUSH_DISTANCE,
    Trace,
    classify_failure,
    count_labels,
)


def trace(touched: list[bool], rise: list[float], offset: list[float] | None = None) -> Trace:
    offset = offset if offset is not None else [0.0] * len(touched)
    return Trace(np.array(touched), np.array(rise), np.array(offset))


def test_no_contact_is_never_touched_even_if_the_cube_moved() -> None:
    assert classify_failure(trace([False] * 4, [0, 0.02, 0.02, 0], [0, 0.1, 0.1, 0.1])) == (
        "never_touched"
    )


def test_contact_without_lift_or_slide_is_touched_not_lifted() -> None:
    assert classify_failure(trace([False, True, True], [0, 0.001, 0.002])) == "touched_not_lifted"


def test_contact_and_a_long_slide_is_pushed_away() -> None:
    result = classify_failure(trace([True, True], [0.0, 0.001], [0.01, PUSH_DISTANCE + 0.01]))
    assert result == "pushed_away"


def test_lifted_and_back_on_the_table_is_dropped() -> None:
    assert classify_failure(trace([True] * 4, [0, 0.012, 0.015, 0.001])) == "lifted_then_dropped"


def test_lifted_and_still_up_at_the_end_is_timeout_with_cube_low() -> None:
    assert classify_failure(trace([True] * 4, [0, 0.012, 0.015, 0.012])) == "timeout_with_cube_low"


def test_a_lift_wins_over_a_slide() -> None:
    result = classify_failure(trace([True] * 3, [0, 0.01, 0.0], [0.0, 0.2, 0.2]))
    assert result == "lifted_then_dropped"


def test_thresholds_are_inclusive() -> None:
    assert classify_failure(trace([True] * 2, [LIFT_MARGIN, LIFT_MARGIN])) == (
        "timeout_with_cube_low"
    )
    assert classify_failure(trace([True] * 2, [LIFT_MARGIN - 1e-6] * 2, [PUSH_DISTANCE] * 2)) == (
        "pushed_away"
    )
    assert classify_failure(trace([True] * 2, [0.0, 0.0], [PUSH_DISTANCE - 1e-6] * 2)) == (
        "touched_not_lifted"
    )


def test_empty_trace_is_rejected() -> None:
    with pytest.raises(ValueError):
        classify_failure(trace([], []))


def test_count_labels_keeps_every_bucket() -> None:
    counts = count_labels(["never_touched", "never_touched", "lifted_then_dropped"])
    assert list(counts) == list(LABELS)
    assert counts["never_touched"] == 2 and counts["lifted_then_dropped"] == 1
    assert counts["pushed_away"] == 0 and sum(counts.values()) == 3


def test_count_labels_rejects_unknown_names() -> None:
    with pytest.raises(ValueError):
        count_labels(["never_touched", "mystery"])
