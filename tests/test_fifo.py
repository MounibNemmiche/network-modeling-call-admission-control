"""Packet boundaries, multiplexing order and HW2 compatibility."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bottleneck
from fifo import serve
import shaper


def test_finite_waiting_capacity_and_ties():
    result = serve([0, 0, 0, 1, 1, 3], [10, 10, 1, 10, 1, 12], 10, 10, record_events=True)
    np.testing.assert_array_equal(result["drop"], [False, False, True, False, True, False])
    np.testing.assert_equal(result["start"], [0, 1, np.nan, 2, np.nan, 3])
    np.testing.assert_equal(result["completion"], [1, 2, np.nan, 3, np.nan, 4.2])
    np.testing.assert_array_equal(result["events"]["time"], [0, 1, 2])
    np.testing.assert_array_equal(result["events"]["waiting"], [10, 10, 0])
    assert result["max_wait"] == 10


def test_link_work_conservation_at_zero_capacity_and_empty_input():
    result = serve([0, 0, 2, 20], [10, 1, 15, 5], 5, 0)
    np.testing.assert_equal(result["completion"], [2, np.nan, 5, 21])
    np.testing.assert_array_equal(result["drop"], [False, True, False, False])
    assert result["max_wait"] == 0
    assert result["events"] is None

    empty = serve([], [], 10, 0, record_events=True)
    assert empty["drop"].size == 0
    np.testing.assert_array_equal(empty["events"]["time"], [0])
    np.testing.assert_array_equal(empty["events"]["waiting"], [0])


@pytest.mark.parametrize("times,lengths,c,capacity", [
    ([2, 1], [1, 1], 10, 100),
    ([0], [1, 2], 10, 100),
    ([0], [1.5], 10, 100),
    ([0], [1], float("inf"), 100),
    ([0], [1], 10, 0.5),
])
def test_rejects_invalid_fifo_inputs(times, lengths, c, capacity):
    with pytest.raises(ValueError):
        serve(times, lengths, c, capacity)


def test_merge_keeps_both_identifiers_and_order_of_tied_packets():
    calls = [
        dict(times=[2, 2, 4], lengths=[7, 8, 2], ids=[4, 6, 8], generated=[0, 0, 1]),
        dict(times=[], lengths=[], ids=[], generated=[]),
        dict(times=[1, 2], lengths=[3, 5], ids=[4, 8], generated=[0, 1]),
    ]
    trace = bottleneck.merge_calls(calls)
    np.testing.assert_array_equal(trace["times"], [1, 2, 2, 2, 4])
    np.testing.assert_array_equal(trace["call_ids"], [3, 1, 1, 3, 1])
    np.testing.assert_array_equal(trace["ids"], [4, 4, 6, 8, 8])
    np.testing.assert_array_equal(trace["lengths"], [3, 7, 8, 5, 2])
    np.testing.assert_array_equal(trace["generated"], [0, 0, 0, 1, 1])
    np.testing.assert_equal(bottleneck.simulate(trace, 10, 0)["start"], [1, 2, np.nan, np.nan, 4])
    assert not len(bottleneck.merge_calls([])["times"])


def test_shadow_uses_all_tied_work_and_drains_during_idle():
    result = bottleneck.shadow_workload([0, 0, .5, 2, 2, 5], [5, 3, 7, 9, 1, 4], 10)
    np.testing.assert_array_equal(result, [8, 8, 10, 10, 10, 4])
    np.testing.assert_array_equal(bottleneck.shadow_workload([], [], 10), [])


def test_shadow_dominates_any_finite_buffer_drop_after_tied_batch():
    times = [0, 0, 1, 1, 3, 3, 3, 4, 8]
    lengths = [2, 1, 1, 2, 8, 7, 9, 1, 2]
    shadow = bottleneck.shadow_workload(times, lengths, 3)
    for capacity in (0, 2, 5, 20):
        result = serve(times, lengths, 3, capacity)
        assert np.all(shadow[result["drop"]] > capacity)


def test_refactored_shaper_matches_hw2_workspace_copy():
    original = (Path(__file__).resolve().parents[3] / "HW 02" /
                "network-modeling-composite-traffic-shaper" / "shaper.py")
    if not original.is_file():
        pytest.skip("Workspace HW2 shaper is optional for the portable HW3 package")
    spec = importlib.util.spec_from_file_location("hw2_shaper_reference", original)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)

    rng = np.random.default_rng(814)
    for _ in range(25):
        times = np.cumsum(rng.integers(0, 8, 150)) / 100
        lengths = rng.integers(1, 1500, len(times))
        ids = np.arange(1, len(times) + 1)
        p = dict(rho=15337.5, b=5000, Bi=int(rng.integers(0, 5000)),
                 mu=23461.9, Bo=int(rng.integers(0, 3000)))
        expected = reference.simulate(times, lengths, ids, p, record_events=True)
        actual = shaper.simulate(times, lengths, ids, p, record_events=True)
        for key in ("release", "start", "completion", "drop", "max_qi", "max_qo"):
            np.testing.assert_equal(actual[key], expected[key])
        for key in ("time", "tokens", "qi", "qo"):
            np.testing.assert_equal(actual["events"][key], expected["events"][key])
