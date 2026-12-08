"""Reproduce the dimensioning, calibration, packet trials and statistical summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import bottleneck
from cac import CAC
import metrics
import shaper
import source


ROOT = Path(__file__).resolve().parent
PHASE_CODES = {"calibration": 1, "main": 2, "confirm": 3}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_config(path):
    """Resolve the fitting input and fingerprint the inputs for safe resumption."""
    path = Path(path).resolve()
    config = _read_json(path)
    fitting = (path.parent / config["fitting"]).resolve()
    fitting_sha256 = hashlib.sha256(fitting.read_bytes()).hexdigest()
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    digest.update(fitting_sha256.encode())
    for name in ("source.py", "shaper.py", "fifo.py", "bottleneck.py", "cac.py", "metrics.py", "experiments.py"):
        digest.update((ROOT / name).read_bytes())
    return config, fitting, digest.hexdigest()


def _controller(config, model, delta=None):
    p = config["shaper"]
    return CAC(
        config["link"]["c_Bps"], p["rho"], p["b"], p["mu"],
        int(model.sizes.max()), config["cac"]["delta_s"] if delta is None else delta,
    )


def _scenario_id(mode, population, capacity):
    return f"{mode}-N{population:02d}-B{capacity}"


def _add_scenario(group, controller, mode, n, buffer, label, epsilon):
    key = _scenario_id(mode, n, buffer)
    if key not in group:
        independent = mode == "independent"
        decision = controller.admit("P3", n, buffer, epsilon)
        group[key] = {
            "id": key, "mode": mode, "n": n, "B_q_bytes": buffer, "labels": [],
            "loss_bound": decision["bound"] if independent else None,
            "time_bound": controller.bound(n, buffer, tagged=False) if independent else None,
            "admitted_by_p3": decision["admitted"] if independent else None,
        }
    group[key]["labels"].append(label)


def _simulated_cases(config, controller):
    capacity = config["link"]["B_q_bytes"]
    primary_epsilon = config["cac"]["primary_epsilon"]
    epsilons = config["cac"]["epsilons"]
    rules = [("P1", None), ("P2", None)] + [("P3", e) for e in epsilons]
    primary_n = controller.max_population("P3", capacity, primary_epsilon)
    main, confirm = {}, {}

    def add(group, n, buffer, label, mode="independent"):
        _add_scenario(group, controller, mode, n, buffer, label, primary_epsilon)

    for policy, epsilon in rules:
        n = controller.max_population(policy, capacity, epsilon)
        label = f"{policy}@{epsilon:g}" if epsilon is not None else policy
        for offset, placement in ((-1, "below"), (0, "at"), (1, "above")):
            if n + offset >= 0:
                add(main, n + offset, capacity, f"{label}:{placement}")

    probes = sorted({capacity, *config["buffer_probe_bytes"]})
    for buffer in probes:
        add(main, primary_n, buffer, f"buffer:{buffer}")
    add(confirm, primary_n, probes[0], f"buffer:{probes[0]}")
    add(confirm, primary_n, capacity, "primary:at")
    add(confirm, primary_n + 1, capacity, "primary:above")

    stress_rules = [("P1", None), ("P2", None), ("P3", primary_epsilon), ("P3", max(epsilons))]
    for policy, epsilon in dict.fromkeys(stress_rules):
        n = controller.max_population(policy, capacity, epsilon)
        label = f"stress:{policy}@{epsilon:g}" if epsilon is not None else f"stress:{policy}"
        for mode in ("independent", "synchronized"):
            add(main, n, capacity, label, mode)
            if policy == "P3" and epsilon == max(epsilons):
                add(confirm, n, capacity, label, mode)
    return {"main": main, "confirm": confirm}, primary_n


def _grids(config):
    curves = config["curves"]
    queue = np.unique(np.r_[
        0, np.geomspace(1, curves["queue_max_bytes"], curves["queue_points"]),
        config["link"]["B_q_bytes"], config["buffer_probe_bytes"],
    ])
    delay = np.unique(np.r_[
        0, np.geomspace(1e-5, curves["delay_max_s"], curves["delay_points"]),
        0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10,
    ])
    return {"queue_bytes": queue.tolist(), "delay_s": delay.tolist()}


def build_design(config, model):
    """Freeze dimensioning and the trials to run, before observing simulation output."""
    controller = _controller(config, model)
    cases, primary_n = _simulated_cases(config, controller)
    grids = _grids(config)
    epsilons = config["cac"]["epsilons"]
    rules = [("P1", None), ("P2", None), ("envelope", None)] + [("P3", e) for e in epsilons]
    sweep = config["dimension_buffer_bytes"]
    if isinstance(sweep, dict):
        sweep = range(sweep["start"], sweep["stop"] + 1, sweep["step"])
    capacity = config["link"]["B_q_bytes"]
    buffers = sorted({capacity, *sweep, *config["buffer_probe_bytes"]})
    dimension = []
    for buffer in buffers:
        for policy, epsilon in rules:
            if policy == "envelope":
                nmax = 0
                while controller.envelope_workload(nmax + 1) <= buffer:
                    nmax += 1
            else:
                nmax = controller.max_population(policy, buffer, epsilon)
            dimension.append({"B_q_bytes": buffer, "policy": policy, "epsilon": epsilon, "nmax": nmax})

    # Provide analytical curves for the primary model-validation population
    # and over-admitted neighbor, one set per population.
    bounds = {}
    for n in (primary_n, primary_n + 1):
        bounds[str(n)] = {
            "time": [controller.bound(n, q, tagged=False) for q in grids["queue_bytes"]],
            "arrival": [controller.bound(n, q, tagged=True) for q in grids["queue_bytes"]],
        }
    sensitivity = []
    for delta in sorted({config["cac"]["delta_s"], *config["cac"]["sensitivity_delta_s"]}):
        variant = _controller(config, model, delta)
        sensitivity.append({
            "delta_s": delta,
            "B_q_bytes": capacity,
            "cases": [
                {"n": n, "time_bound": variant.bound(n, capacity, tagged=False),
                 "loss_bound": variant.bound(n, capacity, tagged=True)}
                for n in (primary_n, primary_n + 1)
            ],
        })
    return {
        "parameters": {
            **config,
            "r_p_Bps": config["shaper"]["mu"],
            "L_max_bytes": int(model.sizes.max()),
            "mean_length_bytes": model.mean_size,
            "mean_on_s": float(model.on.mean()),
            "mean_off_s": float(model.off.mean()),
        },
        "dimension": dimension,
        "primary_n": primary_n,
        "scenarios": cases,
        "grids": grids,
        "bounds": bounds,
        "delta_sensitivity": sensitivity,
    }


def _seed(config, phase, index, call):
    # Explicit components make seed derivation independent of execution order,
    # process count and the number of cases requested.
    state = np.random.SeedSequence([config["master_seed"], PHASE_CODES[phase], index, call])
    return int(state.generate_state(1, dtype=np.uint64)[0])


def _shape(model, seed, duration, parameters):
    trace = source.generate(model, duration, seed)
    shaped = shaper.simulate(trace["times"], trace["lengths"], trace["ids"], parameters)
    return trace, shaped


def _peak_completion(times, lengths, lo, hi, width):
    candidates = np.r_[lo + width, times[(times >= lo + width) & (times < hi)], hi]
    prefix = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    left = np.searchsorted(times, candidates - width, side="right")
    right = np.searchsorted(times, candidates, side="right")
    return float((prefix[right] - prefix[left]).max() / width)


def _peak_wire(starts, completions, rate, lo, hi, width):
    if not len(starts):
        return 0.0
    # Collapse adjacent packet services into line-busy periods.
    gaps = np.flatnonzero(starts[1:] > completions[:-1]) + 1
    open_times = starts[np.r_[0, gaps]]
    close_times = completions[np.r_[gaps - 1, len(starts) - 1]]
    boundaries = np.r_[open_times, close_times]
    endpoints = np.r_[boundaries, boundaries + width, lo + width, hi]
    endpoints = endpoints[(endpoints >= lo + width) & (endpoints <= hi)]
    prefix = np.r_[0.0, np.cumsum(close_times - open_times)]

    def busy_until(times):
        completed = np.searchsorted(close_times, times, side="right")
        previous = prefix[completed]
        next_start = np.r_[open_times, np.inf][completed]
        return previous + np.maximum(0.0, times - next_start)

    return float(rate * (busy_until(endpoints) - busy_until(endpoints - width)).max() / width)


def _max_excess(times, lengths, rate):
    if not len(times):
        return 0.0
    prefix = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    ready = np.minimum.accumulate(prefix[:-1] - rate * times)
    return float(np.max(prefix[1:] - rate * times - ready))


def _calibrate(config, model, phase, index, lo, hi):
    seed = _seed(config, phase, index, 1)
    p = config["shaper"]
    trace, shaped = _shape(model, seed, hi, p)
    source_in_window = (trace["times"] >= lo) & (trace["times"] < hi)
    keep = shaped["drop"] == 0
    times, starts = shaped["completion"][keep], shaped["start"][keep]
    lengths = trace["lengths"][keep]
    in_window = (times >= lo) & (times < hi)
    raw_times = trace["times"][source_in_window]
    raw_lengths = trace["lengths"][source_in_window]
    windows = []
    for width in config["peak_window_s"]:
        if not 0 < width <= hi - lo:
            raise ValueError("Peak-analysis windows must fit the measurement interval")
        windows.append({
            "window_s": width,
            "wire_peak_Bps": _peak_wire(starts, times, p["mu"], lo, hi, width),
            "completion_peak_Bps": _peak_completion(times[in_window], lengths[in_window], lo, hi, width),
            "raw_peak_Bps": _peak_completion(raw_times, raw_lengths, lo, hi, width),
        })
    max_peak_burst = _max_excess(times, lengths, p["mu"])
    max_token_burst = _max_excess(times, lengths, p["rho"])
    lmax = int(model.sizes.max())
    if max_peak_burst > lmax + 0.01 or max_token_burst > p["b"] + lmax + 0.01:
        raise ArithmeticError("A shaped trace violated its deterministic completion envelope")
    return {
        "call_seeds": [seed],
        "packets_generated": int(source_in_window.sum()),
        "packets_shaped": int(in_window.sum()),
        "input_drops": int(np.count_nonzero(source_in_window & (shaped["drop"] == 1))),
        "output_drops": int(np.count_nonzero(source_in_window & (shaped["drop"] == 2))),
        "source_Bps": float(trace["lengths"][source_in_window].sum() / (hi - lo)),
        "shaped_Bps": float(lengths[in_window].sum() / (hi - lo)),
        "peak_excess_bytes": max_peak_burst,
        "token_excess_bytes": max_token_burst,
        "serialization_peak_Bps": float(np.max(lengths / (times - starts), initial=0.0)),
        "windows": windows,
    }


def _offered_call(config, model, seed, lo, hi):
    raw, shaped = _shape(model, seed, hi, config["shaper"])
    completion = shaped["completion"]
    keep = (shaped["drop"] == 0) & (completion < hi)
    generated = (raw["times"] >= lo) & (raw["times"] < hi)
    return {
        "times": completion[keep],
        "lengths": raw["lengths"][keep],
        "ids": raw["ids"][keep],
        "generated": raw["times"][keep],
    }, {
        "packets_generated": int(generated.sum()),
        "input_drops": int(np.count_nonzero(generated & (shaped["drop"] == 1))),
        "output_drops": int(np.count_nonzero(generated & (shaped["drop"] == 2))),
    }


def _measure_cases(config, design, model, phase, index, lo, hi):
    scenarios = design["scenarios"][phase]
    largest = max(s["n"] for s in scenarios.values())
    seeds = [_seed(config, phase, index, call) for call in range(1, largest + 1)]
    shaped, shape_counts = [], []
    for seed in seeds:
        trace, counts = _offered_call(config, model, seed, lo, hi)
        shaped.append(trace)
        shape_counts.append(counts)
    queue_grid = np.asarray(design["grids"]["queue_bytes"])
    delay_grid = np.asarray(design["grids"]["delay_s"])
    capacity_Bps = config["link"]["c_Bps"]
    rows = {}

    for mode in ("independent", "synchronized"):
        mode_scenarios = [s for s in scenarios.values() if s["mode"] == mode]
        if not mode_scenarios:
            continue
        cases_by_population = {}
        for scenario in mode_scenarios:
            cases_by_population.setdefault(scenario["n"], []).append(scenario)
        largest_mode = max(cases_by_population)
        calls = shaped[:largest_mode] if mode == "independent" else shaped[:1] * largest_mode
        largest_trace = bottleneck.merge_calls(calls)
        for n, cases in sorted(cases_by_population.items()):
            if n == largest_mode:
                trace = largest_trace
            else:
                prefix = largest_trace["call_ids"] <= n
                trace = {key: values[prefix] for key, values in largest_trace.items()}
            times = trace["times"]
            workload = bottleneck.shadow_workload(times, trace["lengths"], capacity_Bps)
            shadow = metrics.measure_shadow(times, workload, capacity_Bps, lo, hi, queue_grid)
            for scenario in cases:
                capacity = scenario["B_q_bytes"]
                result = bottleneck.simulate(trace, capacity_Bps, capacity, record_events=True)
                rows[scenario["id"]] = metrics.measure(
                    trace, result, shadow, lo, hi, capacity, queue_grid, delay_grid,
                )
                del result
    return {"call_seeds": seeds, "shaper_counts_by_call": shape_counts, "scenarios": rows}


def _replication_path(output, phase, index):
    return output / "replications" / phase / f"{index:03d}.json"


def _existing(path, fingerprint):
    row = _read_json(path)
    if row["fingerprint"] != fingerprint:
        raise ValueError(f"{path} belongs to a different experiment version")
    return row


def run_phase(config, design, model, output, fingerprint, phase, indices, resume):
    window = config["phases"][phase]
    lo = window["warmup_s"]
    hi = lo + window["measurement_s"]
    if lo < 0 or hi <= lo:
        raise ValueError("Warm-up must be nonnegative and measurement must be positive")
    for index in indices:
        path = _replication_path(output, phase, index)
        if path.exists():
            if not resume:
                raise ValueError(f"{path} already exists. Use --resume to reuse completed runs.")
            _existing(path, fingerprint)
            continue
        if phase == "calibration":
            result = _calibrate(config, model, phase, index, lo, hi)
        else:
            result = _measure_cases(config, design, model, phase, index, lo, hi)
        _write_json(path, {
            "phase": phase, "index": index, "fingerprint": fingerprint,
            "warmup_s": lo, "measurement_s": hi - lo, **result,
        })
        print(f"{phase} replication {index + 1}/{window['replications']} saved", flush=True)


def _write_dimension(output, design):
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "scenarios.json", design)
    with (output / "dimension.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("B_q_bytes", "policy", "epsilon", "nmax"))
        writer.writeheader()
        writer.writerows(design["dimension"])


def _event_counts(records, event="drops"):
    return (
        [record["counts"][event] for record in records],
        [record["counts"]["packets"] for record in records],
    )


def _aggregate_scenario(rows, scenario, resample):
    records = [row["scenarios"][scenario["id"]] for row in rows]
    counts = records[0]["counts"]
    scalar = records[0]["metrics"]
    curves = records[0]["curves"]
    probability_metrics = {
        "utilization", "loss", "waiting_time_at_B", "waiting_time_full",
        "shadow_time_at_B", "tagged_at_B",
    }
    scalar_summaries = {
        key: metrics.aggregate([record["metrics"][key] for record in records], key in probability_metrics)
        for key in scalar
    }
    for key, event in (("loss", "drops"), ("tagged_at_B", "shadow_hits_at_B")):
        scalar_summaries[key] = metrics.ratio_interval(*_event_counts(records, event), resample)
    return {
        "scenario": scenario,
        "runs": len(records),
        "counts": {key: sum(record["counts"][key] for record in records) for key in counts},
        "metrics": scalar_summaries,
        "curves": {
            key: metrics.aggregate([record["curves"][key] for record in records], probability=True)
            for key in curves
        },
    }


def _paired_summaries(rows, cases, primary_n, capacity, resample):
    pairs = []
    primary = _scenario_id("independent", primary_n, capacity)
    for case in cases.values():
        if case["mode"] == "synchronized":
            baseline = _scenario_id("independent", case["n"], case["B_q_bytes"])
            pairs.append((case["id"], baseline))
        elif case["n"] == primary_n and case["B_q_bytes"] != capacity:
            pairs.append((case["id"], primary))
    keys = ("loss", "utilization", "p95_delay_s", "mean_waiting_bytes")
    out = {}
    for variant, baseline in pairs:
        variant_records = [row["scenarios"][variant] for row in rows]
        baseline_records = [row["scenarios"][baseline] for row in rows]
        deltas = {key: [] for key in keys}
        for variant_record, baseline_record in zip(variant_records, baseline_records):
            variant_row = variant_record["metrics"]
            baseline_row = baseline_record["metrics"]
            for key in keys:
                a, b = variant_row[key], baseline_row[key]
                if a is not None and b is not None:
                    deltas[key].append(a - b)
        difference = {key: metrics.aggregate(values) for key, values in deltas.items()}
        difference["loss"] = metrics.ratio_interval(
            *_event_counts(variant_records), resample, baseline=_event_counts(baseline_records),
        )
        out[variant] = {"baseline": baseline, "difference": difference}
    return out


def _summarize_calibration(rows):
    scalars = (
        "source_Bps", "shaped_Bps", "peak_excess_bytes", "token_excess_bytes", "serialization_peak_Bps",
        "packets_generated", "packets_shaped", "input_drops", "output_drops",
    )
    return {
        "runs": rows,
        "metrics": {key: metrics.aggregate([row[key] for row in rows]) for key in scalars},
        "windows": [
            {
                "window_s": window["window_s"],
                **{
                    key: metrics.aggregate([row["windows"][i][key] for row in rows])
                    for key in ("wire_peak_Bps", "completion_peak_Bps", "raw_peak_Bps")
                },
            }
            for i, window in enumerate(rows[0]["windows"])
        ],
    }


def _write_curves(output, summary):
    grids = summary["design"]["grids"]
    with (output / "curves.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("phase", "scenario", "curve", "threshold", "mean", "lo", "hi"))
        for phase, results in summary["phases"].items():
            for case_id, result in results["scenarios"].items():
                for curve, values in result["curves"].items():
                    if values is None:
                        continue
                    thresholds = grids["delay_s"] if curve == "delay_ccdf" else grids["queue_bytes"]
                    for threshold, mean, lo, hi in zip(thresholds, values["mean"], values["lo"], values["hi"]):
                        writer.writerow((phase, case_id, curve, threshold, mean, lo, hi))


def summarize(config, design, output, fingerprint):
    phases = {}
    capacity = config["link"]["B_q_bytes"]
    for phase in PHASE_CODES:
        rows = []
        for index in range(config["phases"][phase]["replications"]):
            path = _replication_path(output, phase, index)
            if not path.exists():
                raise ValueError(f"Missing completed replication {phase}/{index}")
            rows.append(_existing(path, fingerprint))
        if phase == "calibration":
            calibration = _summarize_calibration(rows)
        else:
            cases = design["scenarios"][phase]
            bootstrap_seed = _seed(config, phase, 0, 0)
            rng = np.random.default_rng(bootstrap_seed)
            resample = rng.integers(len(rows), size=(config["bootstrap_resamples"], len(rows)))
            phases[phase] = {
                "scenarios": {key: _aggregate_scenario(rows, case, resample) for key, case in cases.items()},
                "paired": _paired_summaries(rows, cases, design["primary_n"], capacity, resample),
                "bootstrap_seed": bootstrap_seed,
            }
    summary = {"fingerprint": fingerprint, "design": design, "calibration": calibration, "phases": phases}
    _write_dimension(output, design)
    _write_json(output / "summary.json", summary)
    _write_curves(output, summary)


def _parse_indices(value, count):
    if value is None:
        return range(count)
    selected = set()
    for field in value.split(","):
        start, separator, end = field.partition("-")
        first = int(start)
        last = int(end) if separator else first
        if not 0 <= first <= last < count:
            raise ValueError(f"Replication indices must be between 0 and {count - 1}")
        selected.update(range(first, last + 1))
    return sorted(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "study.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--stage", choices=("all", "dimension", *PHASE_CODES, "summarize"), default="all",
    )
    parser.add_argument("--replication", help="Zero-based indices, for example 0,2-5")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        if args.replication is not None and args.stage not in PHASE_CODES:
            raise ValueError("--replication requires calibration, main or confirm")
        config, fitting, fingerprint = load_config(args.config)
        model = source.fit(fitting)
        design = build_design(config, model)
        if args.stage in ("dimension", "all"):
            _write_dimension(args.output, design)
        for phase in PHASE_CODES:
            if args.stage in (phase, "all"):
                indices = _parse_indices(args.replication, config["phases"][phase]["replications"])
                run_phase(config, design, model, args.output, fingerprint, phase, indices, args.resume)
        if args.stage in ("summarize", "all"):
            summarize(config, design, args.output, fingerprint)
    except (ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
