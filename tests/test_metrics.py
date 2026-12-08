import numpy as np
import pytest

import bottleneck
from experiments import _peak_completion
import metrics


def test_packet_loss_time_occupancy_and_arrival_workload_use_distinct_denominators():
    times = np.array([0.0, 0.1, 0.2, 1.0])
    lengths = np.array([100, 70, 40, 56])
    trace = {"times": times, "lengths": lengths, "generated": times}
    grid = np.array([0.0, 50.0, 100.0])
    result = bottleneck.simulate(trace, 100, 100, record_events=True)
    workload = bottleneck.shadow_workload(times, lengths, 100)
    shadow = metrics.measure_shadow(times, workload, 100, 0.0, 3.0, grid)
    row = metrics.measure(trace, result, shadow, 0.0, 3.0, 100, grid, np.array([1.0]))

    assert row["counts"]["drops"] == 1
    assert row["counts"]["shadow_hits_at_B"] == 3
    assert row["metrics"]["loss"] == 0.25
    assert row["metrics"]["tagged_at_B"] == 0.75
    assert row["metrics"]["shadow_time_at_B"] == pytest.approx((1.66 - 0.1) / 3)
    assert row["metrics"]["waiting_time_at_B"] == 0
    assert row["metrics"]["mean_waiting_bytes"] == pytest.approx((70 * 0.9 + 56 * 0.7) / 3)
    assert row["metrics"]["utilization"] == pytest.approx(2.26 / 3)


def test_loss_is_pooled_and_bootstrap_preserves_pairing():
    resample = np.array([[0, 0], [1, 0], [1, 1]])
    counts = [0, 5], [1, 9]
    estimate = metrics.ratio_interval(*counts, resample)
    assert estimate["mean"] == 0.5
    assert estimate["lo"] < estimate["hi"]
    paired = metrics.ratio_interval(*counts, resample, baseline=counts)
    assert paired["mean"] == 0
    assert paired["lo"] is None
    assert metrics.ratio_interval([0, 0], counts[1], resample)["hi"] is None


def test_peak_in_first_full_window_with_no_packet_at_its_right_endpoint():
    rate = _peak_completion(np.array([0.1]), np.array([1452]), 0.0, 1.0, 0.25)
    assert rate == 5808
