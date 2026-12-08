"""Merge shaped calls and simulate their shared bottleneck in logical time."""

import numpy as np

from fifo import packet_arrays, serve, service_rate


def merge_calls(calls):
    """Merge shaped traces, assigning call IDs in the order of the input list.

    Each trace contains LBF completion times, original packet lengths and IDs,
    and source generation times. Ties use call ID and then local FIFO order.
    """
    columns = {key: [] for key in ("times", "lengths", "ids", "generated", "call_ids")}
    for call_id, call in enumerate(calls, start=1):
        times, lengths = packet_arrays(call["times"], call["lengths"])
        ids = np.asarray(call["ids"])
        generated = np.asarray(call["generated"], dtype=np.float64)
        if ids.shape != times.shape or generated.shape != times.shape:
            raise ValueError("Call IDs and generation times must match its packet trace")
        if ids.size and ids.dtype.kind not in "iu":
            raise ValueError("Packet IDs must be positive integers")
        ids = ids.astype(np.int64, copy=False)
        if np.any(ids <= 0) or (np.any(ids[1:] <= ids[:-1]) and len(np.unique(ids)) != len(ids)):
            raise ValueError("Packet IDs must be unique positive signed 64-bit integers within a call")
        if not np.all(np.isfinite(generated)) or np.any(generated < 0) or np.any(generated > times):
            raise ValueError("Generation timestamps must precede or equal their LBF completions")
        columns["times"].append(times)
        columns["lengths"].append(lengths)
        columns["ids"].append(ids)
        columns["generated"].append(generated)
        columns["call_ids"].append(np.full(len(times), call_id, dtype=np.int64))

    if not columns["times"]:
        return {key: np.empty(0, dtype=np.float64 if key in {"times", "generated"} else np.int64)
                for key in columns}
    trace = {key: np.concatenate(parts) for key, parts in columns.items()}
    order = np.argsort(trace["times"], kind="stable")
    return {key: values[order] for key, values in trace.items()}


def simulate(trace, c, capacity, record_events=False):
    """Serve the merged offered packets through the finite waiting FIFO."""
    return serve(trace["times"], trace["lengths"], c, capacity, record_events=record_events)


def shadow_workload(times, lengths, c):
    """Return infinite-buffer workload in bytes after each whole tied batch.

    This includes remaining service of any packet in transmission. Workload
    decreases at rate c between arrivals until it reaches zero. All packets in
    a tied batch have the same reported post-arrival workload.
    """
    times, lengths = packet_arrays(times, lengths)
    c = service_rate(c)
    if not len(times):
        return np.empty(0, dtype=np.float64)

    batch_starts = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1]
    batch_times = times[batch_starts]
    batch_bytes = np.add.reduceat(lengths, batch_starts, dtype=np.float64)
    workload_after = np.empty(len(batch_times), dtype=np.float64)
    previous, workload = float(batch_times[0]), 0.0
    for index, (arrival, offered_bytes) in enumerate(zip(batch_times, batch_bytes)):
        arrival = float(arrival)
        workload = max(0.0, workload - c * (arrival - previous)) + float(offered_bytes)
        workload_after[index] = workload
        previous = arrival

    return np.repeat(workload_after, np.diff(np.r_[batch_starts, len(times)]))
