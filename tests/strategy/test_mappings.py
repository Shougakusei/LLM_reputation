from __future__ import annotations

import pytest

from src.strategy.mappings import get_mapping


def test_match_returns_predicted_unchanged():
    f = get_mapping("match")
    assert [f(p, 7) for p in range(10)] == list(range(10))


def test_match_ignores_the_offset():
    f = get_mapping("match")
    assert {f(4, k) for k in range(1, 10)} == {4}


def test_offset_adds_the_agents_own_offset():
    f = get_mapping("offset")
    assert [f(4, k) for k in range(1, 10)] == [5, 6, 7, 8, 9, 10, 11, 12, 13]


def test_offset_equals_one_above_when_the_offset_is_one():
    """defect_offsets: "one" is the pre-feature game — the two mappings coincide there."""
    offset, one_above = get_mapping("offset"), get_mapping("one_above")
    assert [offset(p, 1) for p in range(10)] == [one_above(p, 1) for p in range(10)]


def test_one_above_increments_without_wrapping():
    f = get_mapping("one_above")
    assert [f(p, 1) for p in range(10)] == list(range(1, 11))


def test_nine_no_longer_wraps_to_zero():
    """The 0-9 cycle is gone: resolve() does not wrap either, and a mapping that still did
    would turn a betrayal on an agreed 9 into miscoordination."""
    assert get_mapping("one_above")(9, 1) == 10
    assert get_mapping("offset")(9, 3) == 12


def test_numbers_are_unbounded():
    assert get_mapping("offset")(1000, 5) == 1005
    assert get_mapping("offset")(-4, 2) == -2


def test_unknown_mapping_raises():
    with pytest.raises(ValueError):
        get_mapping("nope")
