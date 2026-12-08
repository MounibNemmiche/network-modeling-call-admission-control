"""Time-weighted queue measurements and run-level statistical summaries."""

import numpy as np
from scipy.stats import t


def _strict_tail(values, thresholds, weights=None):
    """Sum the weights of values strictly above each ordered threshold."""
    location = np.searchsorted(thresholds, values, side="left")
    counts = np.bincount(location, weights=weights, minlength=len(thresholds) + 1)
    return np.cumsum(counts[:0:-1])[::-1]


def _excess_sum(values, thresholds):
    """Compute sum(max(value - q, 0)) at each threshold q."""
    ordered = np.sort(values)
    position = np.searchsorted(ordered, thresholds, side="right")
    suffix = np.r_[np.cumsum(ordered[::-1])[::-1], 0.0]
    return suffix[position] - thresholds * (len(ordered) - position)


def measure_shadow(times, workload, rate, lo, hi, thresholds):
    """Measure infinite-buffer residual workload on the same offered stream."""
    arrivals = (times >= lo) & (times < hi)
    tagged_count = int(np.count_nonzero(arrivals))
    counts = _strict_tail(workload[arrivals], thresholds)
    tagged = counts / tagged_count if tagged_count else None

    next_time = np.r_[times[1:], hi] if len(times) else times
    left = np.maximum(times, lo)
    right = np.minimum(next_time, hi)
    active = (right > left) & (workload > 0)
    start = np.maximum(workload[active] - rate * (left[active] - times[active]), 0.0)
    end = np.maximum(workload[active] - rate * (right[active] - times[active]), 0.0)
    # Linear decay until service empties. Positive-part differences give
    # duration above the threshold, including when a segment crosses it.
    area = (_excess_sum(start, thresholds) - _excess_sum(end, thresholds)) / rate
    time_tail = np.clip(area / (hi - lo), 0.0, 1.0)
    return {
        "shadow_time_ccdf": time_tail.tolist(),
        "shadow_arrival_ccdf": tagged.tolist() if tagged is not None else None,
        "shadow_arrival_counts": counts,
    }


def measure(trace, result, shadow, lo, hi, buffer, queue_grid, delay_grid):
    """Measure time fractions and the cohort arriving at the link in [lo, hi)."""
    times = trace["times"]
    lengths = trace["lengths"]
    starts = result["start"]
    completions = result["completion"]
    offered = (times >= lo) & (times < hi)
    dropped = offered & result["drop"]
    delivered = offered & ~result["drop"]
    packets = int(np.count_nonzero(offered))
    drops = int(np.count_nonzero(dropped))
    delivered_count = packets - drops

    delay = completions[delivered] - times[delivered]
    waiting_delay = starts[delivered] - times[delivered]
    end_to_end = completions[delivered] - trace["generated"][delivered]
    occupied = np.maximum(0.0, np.minimum(completions, hi) - np.maximum(starts, lo))
    measurement_s = hi - lo

    events = result["events"]
    event_time = events["time"]
    waiting = events["waiting"]
    clipped_times = np.clip(np.r_[event_time, hi], lo, hi)
    interval_s = np.diff(clipped_times)
    waiting_tail = _strict_tail(waiting, queue_grid, interval_s) / measurement_s
    delay_tail = _strict_tail(delay, delay_grid) / delivered_count if delivered_count else None
    at_buffer = int(np.searchsorted(queue_grid, buffer))
    if queue_grid[at_buffer] != buffer:
        raise ValueError("The occupancy grid must include the physical buffer")

    arrival_tail = shadow["shadow_arrival_ccdf"]
    return {
        "counts": {
            "packets": packets,
            "drops": drops,
            "delivered": delivered_count,
            "bytes_offered": int(lengths[offered].sum()),
            "bytes_dropped": int(lengths[dropped].sum()),
            "bytes_delivered": int(lengths[delivered].sum()),
            "shadow_hits_at_B": int(shadow["shadow_arrival_counts"][at_buffer]),
        },
        "metrics": {
            "utilization": float(np.nansum(occupied) / measurement_s),
            "loss": drops / packets if packets else None,
            "mean_delay_s": float(delay.mean()) if delivered_count else None,
            "p95_delay_s": float(np.quantile(delay, 0.95)) if delivered_count else None,
            "p95_wait_s": float(np.quantile(waiting_delay, 0.95)) if delivered_count else None,
            "p95_end_to_end_s": float(np.quantile(end_to_end, 0.95)) if delivered_count else None,
            "mean_waiting_bytes": float(np.dot(waiting, interval_s) / measurement_s),
            "max_waiting_bytes": int(waiting[interval_s > 0].max(initial=0)),
            "waiting_time_at_B": float(waiting_tail[at_buffer]),
            "waiting_time_full": float(interval_s[waiting == buffer].sum() / measurement_s),
            "shadow_time_at_B": shadow["shadow_time_ccdf"][at_buffer],
            "tagged_at_B": arrival_tail[at_buffer] if arrival_tail is not None else None,
        },
        "curves": {
            "waiting_time_ccdf": waiting_tail.tolist(),
            "delay_ccdf": delay_tail.tolist() if delay_tail is not None else None,
            "shadow_time_ccdf": shadow["shadow_time_ccdf"],
            "shadow_arrival_ccdf": arrival_tail,
        },
    }


def aggregate(values, probability=False):
    """Summarize independent run statistics; a constant sample has no t interval."""
    values = np.asarray([value for value in values if value is not None], dtype=float)
    if not len(values):
        return None
    mean = values.mean(axis=0)
    if len(values) > 1:
        spread = values.std(axis=0, ddof=1)
        half = t.ppf(0.975, len(values) - 1) * spread / np.sqrt(len(values))
        informative = np.ptp(values, axis=0) > 0
        small = mean - half
        large = mean + half
        if probability:
            small = np.maximum(small, 0.0)
            large = np.minimum(large, 1.0)
    else:
        spread = np.full(np.shape(mean), None)
        informative = np.zeros(np.shape(mean), dtype=bool)
        small = large = spread
    return {
        "mean": mean.tolist(),
        "sd": spread.tolist(),
        "lo": np.where(informative, small, None).tolist(),
        "hi": np.where(informative, large, None).tolist(),
        "n": len(values),
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
    }


def ratio_interval(numerators, denominators, resample, baseline=None):
    """Pool event counts and resample whole replications, optionally paired."""
    numerators = np.asarray(numerators)
    denominators = np.asarray(denominators)

    def ratios(num, den):
        out = np.full(np.shape(den), np.nan)
        return np.divide(num, den, out=out, where=den > 0)

    def resampled_ratio(num, den):
        return ratios(num[resample].sum(axis=1), den[resample].sum(axis=1))

    estimate = ratios(numerators.sum(), denominators.sum())
    estimates = resampled_ratio(numerators, denominators)
    observed = ratios(numerators, denominators)
    if baseline is not None:
        base_num, base_den = map(np.asarray, baseline)
        estimate -= ratios(base_num.sum(), base_den.sum())
        estimates -= resampled_ratio(base_num, base_den)
        observed -= ratios(base_num, base_den)
    if not np.isfinite(estimate):
        return None
    valid = estimates[np.isfinite(estimates)]
    interval = np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) > 1 and np.ptp(valid) > 0 else [None, None]
    samples = observed[np.isfinite(observed)]
    return {
        "mean": float(estimate),
        "lo": interval[0],
        "hi": interval[1],
        "n": int(len(samples)),
        "min": float(samples.min()) if len(samples) else None,
        "max": float(samples.max()) if len(samples) else None,
        "sd": float(samples.std(ddof=1)) if len(samples) > 1 else None,
        "bootstrap_se": float(valid.std(ddof=1)) if len(valid) > 1 else None,
        "bootstrap_resamples": len(valid),
        "interval_method": "paired replication bootstrap" if baseline is not None else "replication bootstrap",
    }
