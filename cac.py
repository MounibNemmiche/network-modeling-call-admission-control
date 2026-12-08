"""Deterministic and statistical admission for identical shaped calls."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real

import numpy as np


def _population(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("Population must be a nonnegative integer")
    return int(n)


def _nonnegative(value, name):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _policy_inputs(policy, buffer, epsilon):
    if not isinstance(policy, str) or policy.upper() not in {"P1", "P2", "P3"}:
        raise ValueError("Policy must be P1, P2, or P3")
    policy = policy.upper()
    buffer = _nonnegative(buffer, "Buffer capacity")
    if policy == "P3":
        epsilon = _nonnegative(epsilon, "Epsilon")
        if not 0 < epsilon < 1:
            raise ValueError("Epsilon must lie strictly between zero and one")
    return policy, buffer, epsilon


def _decimal(value):
    # Treat a configured decimal boundary as exact for rate equality and floors.
    return Fraction(str(value))


@dataclass(frozen=True)
class CAC:
    """Rates are bytes/s, burst, packet and buffer sizes are bytes, and delta is seconds."""

    c: float
    rho: float
    b: float
    mu: float
    lmax: float
    delta: float = 0.1

    def __post_init__(self):
        for name in ("c", "rho", "b", "mu", "lmax", "delta"):
            value = _nonnegative(getattr(self, name), name)
            if value == 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)

    def envelope_workload(self, n: int) -> float:
        """Return the supremum of n*alpha(u) - c*u over u >= 0.

        The whole-packet completion envelope is alpha(u) = min(mu*u + Lmax,
        rho*u + b + Lmax). Its maximum excess occurs at zero or at the
        intersection of the two lines, unless the excess grows indefinitely.
        """
        n = _population(n)
        capacity = _decimal(self.c)
        if n * _decimal(min(self.rho, self.mu)) > capacity:
            return math.inf
        workload = n * self.lmax
        peak_excess = float(n * _decimal(self.mu) - capacity)
        if peak_excess > 0:
            intersection = self.b / (self.mu - self.rho)
            workload += peak_excess * intersection
        return workload

    def bound(self, n: int, threshold: float, tagged: bool) -> float:
        """Bound post-batch workload exceedance at an arbitrary or tagged packet time.

        At a tagged time, condition on the tagged call and allocate its full
        envelope. The other calls are independent and stationary. At an
        arbitrary time every call contributes a random interval total.
        """
        n = _population(n)
        threshold = _nonnegative(threshold, "Workload threshold")
        rate_slack = float(_decimal(self.c) - n * _decimal(self.rho))
        if rate_slack >= 0 and self.envelope_workload(n) <= threshold:
            return 0.0
        if rate_slack <= 0:
            return 1.0

        burst = self.b + self.lmax
        # A true lookback can only exceed the threshold before this horizon.
        # Round each lookback up for arrivals and down for the guaranteed service.
        horizon = (n * burst - threshold) / (rate_slack * self.delta)
        last_window = math.ceil(horizon)
        random_calls = n - int(tagged)
        total = 0.0
        chunk_size = 16384
        for first in range(1, last_window + 1, chunk_size):
            stop = min(first + chunk_size, last_window + 1)
            windows = np.arange(first, stop, dtype=float)
            durations = windows * self.delta
            limits = np.minimum(self.mu * durations + self.lmax,
                                self.rho * durations + burst)
            required = threshold + self.c * ((windows - 1) * self.delta)
            possible = n * limits > required
            if not np.any(possible):
                continue
            if random_calls == 0:
                return 1.0

            limits = limits[possible]
            required = required[possible]
            if tagged:
                required = required - limits
            z = required / (random_calls * limits)
            p = np.minimum(1.0, self.rho * durations[possible] / limits)
            if np.any(z <= p):
                return 1.0

            # The convex MGF chord replaces each [0, a] byte total with a
            # Bernoulli endpoint of mean at most rho*u. Optimize Chernoff in
            # closed form. Here p < z < 1 apart from floating-point rounding.
            z = np.minimum(z, math.nextafter(1.0, 0.0))
            divergence = z * (np.log(z) - np.log(p))
            divergence += (1.0 - z) * (np.log1p(-z) - np.log1p(-p))
            total += float(np.sum(np.exp(-random_calls * divergence)))
            if total >= 1.0:
                return 1.0
        return total

    def admit(self, policy: str, n: int, buffer: float, epsilon: float | None = None) -> dict:
        """Assess the population after including the requested call."""
        n = _population(n)
        policy, buffer, epsilon = _policy_inputs(policy, buffer, epsilon)
        workload = self.envelope_workload(n)
        bound = None
        if policy == "P3":
            bound = self.bound(n, buffer, tagged=True)
            admitted = bound < epsilon
        else:
            admitted = n <= self.max_population(policy, buffer)
        return {"policy": policy, "population": n, "admitted": admitted,
                "bound": bound, "envelope_workload": workload if math.isfinite(workload) else None}

    def max_population(self, policy: str, buffer: float, epsilon: float | None = None) -> int:
        """Return the largest population admitted by the selected rule."""
        policy, buffer, epsilon = _policy_inputs(policy, buffer, epsilon)
        capacity = _decimal(self.c)
        if policy == "P1":
            return capacity // _decimal(self.mu)
        rate_limit = capacity // _decimal(self.rho)
        if policy == "P2":
            return min(rate_limit, _decimal(buffer) // _decimal(self.b))

        # The tagged loss bound is nondecreasing in the number of calls.
        low, high = 0, rate_limit + 1
        while low + 1 < high:
            middle = (low + high) // 2
            if self.bound(middle, buffer, tagged=True) < epsilon:
                low = middle
            else:
                high = middle
        return low
