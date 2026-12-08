"""Work-conserving FIFO with a byte limit on waiting packets."""

from collections import deque
import math
from numbers import Integral

import numpy as np


def packet_arrays(times, lengths):
    """Normalize an ordered packet arrival trace without discarding tied rows."""
    times = np.asarray(times, dtype=np.float64)
    lengths = np.asarray(lengths)
    if times.ndim != 1 or lengths.ndim != 1 or len(times) != len(lengths):
        raise ValueError("Packet times and lengths must be matching one-dimensional arrays")
    if not np.all(np.isfinite(times)) or np.any(times < 0) or np.any(times[1:] < times[:-1]):
        raise ValueError("Packet times must be finite, nonnegative, and nondecreasing")
    if lengths.size and lengths.dtype.kind not in "iu":
        raise ValueError("Packet lengths must be positive integers")
    lengths = lengths.astype(np.int64, copy=False)
    if np.any(lengths <= 0):
        raise ValueError("Packet lengths must be positive signed 64-bit integers")
    return times, lengths


def service_rate(rate):
    if isinstance(rate, (bool, np.bool_)):
        raise ValueError("Service rate must be positive and finite")
    rate = float(rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Service rate must be positive and finite")
    return rate


def serve(times, lengths, rate, capacity, record_events=False):
    """Return start, completion, drop, max_wait, and optional waiting events.

    The packet in service does not occupy the waiting buffer. A packet that
    fits exactly can join the queue, while an idle link accepts a packet
    directly even at zero waiting capacity. Completions and movement of
    existing waiting packets precede tied arrivals. Arrival ties keep input
    order. Event levels describe the state after all actions at each time.
    """
    times, lengths = packet_arrays(times, lengths)
    rate = service_rate(rate)
    if isinstance(capacity, (bool, np.bool_)) or not isinstance(capacity, Integral) or capacity < 0:
        raise ValueError("Waiting capacity must be a nonnegative integer byte count")
    capacity = int(capacity)

    start = np.full(len(times), np.nan)
    completion = np.full(len(times), np.nan)
    drop = np.zeros(len(times), dtype=bool)
    pending = deque()
    waiting = max_wait = 0
    for index, (arrival, size) in enumerate(zip(times, lengths)):
        arrival, size = float(arrival), int(size)
        while pending and pending[0][0] <= arrival:
            pending.popleft()
            if pending:
                waiting -= pending[0][1]

        if not pending:
            begin = arrival
        elif waiting + size <= capacity:
            begin = pending[-1][0]
            waiting += size
            max_wait = max(max_wait, waiting)
        else:
            drop[index] = True
            continue

        finish = begin + size / rate
        if not math.isfinite(finish) or finish <= begin:
            raise ValueError("Rate/timestamps cannot represent a positive packet transmission")
        start[index], completion[index] = begin, finish
        pending.append((finish, size))

    events = None
    if record_events:
        # A waiting packet contributes its full length from arrival until service
        # starts. Both sequences are sorted by FIFO order, including ties.
        queued = start > times
        entries, exits = times[queued], start[queued]
        event_times = np.union1d(np.r_[0.0, entries], exits)
        cumulative = np.r_[0, np.cumsum(lengths[queued], dtype=np.int64)]
        entered = np.searchsorted(entries, event_times, side="right")
        exited = np.searchsorted(exits, event_times, side="right")
        events = {"time": event_times, "waiting": cumulative[entered] - cumulative[exited]}

    return {"start": start, "completion": completion, "drop": drop,
            "max_wait": max_wait, "events": events}
