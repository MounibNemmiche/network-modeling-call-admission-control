"""Check admission boundaries and the buffered probability calculation."""

import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cac import CAC


@pytest.fixture
def homework_cac():
    return CAC(c=5_250_000, rho=350596.3370833333, b=5_250_385,
               mu=1308892.9917777777, lmax=1452)


def test_deterministic_rules_include_equality():
    cac = CAC(c=12, rho=3, b=8, mu=6, lmax=2)
    assert cac.max_population("P1", 0) == 2
    assert cac.admit("P1", 2, 0)["admitted"]
    assert not cac.admit("P1", 3, 0)["admitted"]
    assert cac.max_population("P2", 32) == 4
    assert cac.admit("P2", 4, 32)["admitted"]
    assert not cac.admit("P2", 4, 31)["admitted"]
    assert cac.max_population("P2", 0) == 0
    assert cac.max_population("P2", 100) == 4


def test_decimal_rate_equality_and_exact_workload_boundary():
    cac = CAC(c=0.3, rho=0.1, b=1, mu=0.1, lmax=1)
    assert cac.max_population("P1", 0) == 3
    assert cac.max_population("P2", 3) == 3
    assert cac.envelope_workload(3) == 3
    assert cac.bound(3, 3, tagged=True) == 0
    assert cac.bound(3, math.nextafter(3, 0), tagged=True) == 1
    assert cac.max_population("P3", 3, 0.01) == 3
    assert cac.max_population("P3", 2, 0.01) == 2
    assert cac.envelope_workload(4) == math.inf


def test_envelope_maximum_at_the_intersection():
    cac = CAC(c=4, rho=1, b=1, mu=3, lmax=1)
    assert cac.envelope_workload(0) == 0
    assert cac.envelope_workload(1) == 1
    assert cac.envelope_workload(2) == 3
    assert cac.envelope_workload(4) == 8
    assert math.isinf(cac.envelope_workload(5))


def test_one_window_random_time_chernoff():
    cac = CAC(c=4, rho=1, b=1, mu=3, lmax=1, delta=0.6)
    threshold = 2.9
    # The lookback ends before the first full grid interval. Only its term remains.
    cap = 2.6
    z = threshold / (2 * cap)
    p = 0.6 / cap
    expected = ((p / z) ** z * ((1 - p) / (1 - z)) ** (1 - z)) ** 2
    assert cac.bound(2, threshold, tagged=False) == pytest.approx(expected)
    assert cac.bound(2, threshold, tagged=True) == 1


def test_main_capacities_and_distinct_packet_and_time_tails(homework_cac):
    cac = homework_cac
    buffer = 28_000_000
    assert cac.max_population("P1", buffer) == 4
    assert cac.max_population("P2", buffer) == 5
    assert [cac.max_population("P3", buffer, eps) for eps in (0.001, 0.01, 0.1)] == [7, 8, 9]
    tagged = cac.bound(8, buffer, tagged=True)
    ordinary = cac.bound(8, buffer, tagged=False)
    assert tagged == pytest.approx(0.0011711259)
    assert ordinary == pytest.approx(0.0003226339)
    assert not cac.admit("P3", 8, buffer, tagged)["admitted"]
    assert cac.admit("P3", 8, buffer, math.nextafter(tagged, 1))["admitted"]


def test_bound_monotonicity(homework_cac):
    cac = homework_cac
    for tagged in (False, True):
        across_calls = [cac.bound(n, 28_000_000, tagged) for n in range(16)]
        across_buffer = [cac.bound(9, q, tagged) for q in range(0, 40_000_001, 1_000_000)]
        assert across_calls == sorted(across_calls)
        assert across_buffer == sorted(across_buffer, reverse=True)


def test_zero_calls_and_single_tagged_call(homework_cac):
    cac = homework_cac
    assert cac.bound(0, 0, tagged=True) == 0
    assert cac.bound(0, 0, tagged=False) == 0
    assert cac.bound(1, cac.lmax, tagged=True) == 0
    assert cac.bound(1, cac.lmax - 1, tagged=True) == 1
    assert cac.max_population("P3", 0, 0.01) == 0


@pytest.mark.parametrize("n, buffer, epsilon", [(-1, 0, 0.1), (0, -1, 0.1), (0, 0, 0),
                                               (0, 0, 1), (0, 0, None), (1.5, 0, 0.1)])
def test_rejects_invalid_policy_inputs(homework_cac, n, buffer, epsilon):
    with pytest.raises(ValueError):
        homework_cac.admit("P3", n, buffer, epsilon)
