"""Reproduce the vector report figures and LaTeX numbers from saved results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from cac import CAC

ROOT = Path(__file__).resolve().parent
COLORS = ("#007478", "#8d4771", "#244879")


def case(summary, phase, label, mode="independent"):
    matches = [
        row for row in summary["phases"][phase]["scenarios"].values()
        if label in row["scenario"]["labels"] and row["scenario"]["mode"] == mode
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one scenario for {phase}/{label}/{mode}; found {len(matches)}")
    return matches[0]


def metric(row, name):
    return row["metrics"][name]["mean"]


def curve(row, name):
    return np.asarray(row["curves"][name]["mean"], dtype=float)


def positive(values):
    return np.where(values > 0, values, np.nan)


def probability(value):
    if value == 0:
        return "0"
    if value >= 1e-4:
        return f"{100 * value:.3g}"
    return f"{100 * value:.4f}".rstrip("0").rstrip(".") if value >= 1e-6 else r"$<0.0001$"


def admission(design, config, destination):
    nominal = config["link"]["B_q_bytes"] / 1e6
    fig, axis = plt.subplots(figsize=(7.1, 2.45), layout="constrained")
    groups = [("P1", None, "#444444", "--"), ("P2", None, "#8f6727", "-.")]
    groups += [("P3", e, color, "-") for e, color in zip(config["cac"]["epsilons"], COLORS)]
    for policy, epsilon, color, line in groups:
        rows = [r for r in design["dimension"]
                if r["policy"] == policy and r["epsilon"] == epsilon]
        rows.sort(key=lambda r: r["B_q_bytes"])
        label = policy if epsilon is None else f"P3 at {100 * epsilon:g}%"
        axis.step([r["B_q_bytes"] / 1e6 for r in rows], [r["nmax"] for r in rows],
                  where="post", label=label, color=color, linestyle=line, linewidth=1.5)
    axis.axvline(nominal, color="#888888", linestyle=":", linewidth=1)
    axis.set(xlabel="Bottleneck waiting capacity $B_q$ (MB)", ylabel="Maximum calls", xlim=(0, None))
    axis.yaxis.set_major_locator(MultipleLocator(2))
    axis.grid(alpha=.22)
    axis.legend(loc="lower right", ncol=2, fontsize=8, framealpha=.95)
    fig.savefig(destination)
    plt.close(fig)


def queue_and_delay(summary, config, cac, destination):
    primary = config["cac"]["primary_epsilon"]
    b = config["link"]["B_q_bytes"]
    tag = f"P3@{primary:g}"
    at = case(summary, "main", tag + ":at")
    above = case(summary, "main", tag + ":above")
    grids = summary["design"]["grids"]
    q = np.asarray(grids["queue_bytes"], dtype=float)
    d = np.asarray(grids["delay_s"], dtype=float)
    fig, (queue, delay) = plt.subplots(1, 2, figsize=(7.2, 2.55), layout="constrained")

    n = at["scenario"]["n"]
    for row, color in [(at, COLORS[0]), (above, COLORS[2])]:
        population = row["scenario"]["n"]
        queue.plot(q / 1e6, positive(curve(row, "shadow_time_ccdf")), color=color,
                   label=f"Workload, {population} calls")
        bound = np.asarray([cac.bound(population, threshold, tagged=False) for threshold in q])
        queue.plot(q / 1e6, positive(bound), color=color, linestyle="--",
                   label=f"Bound, {population} calls")
    queue.plot(q / 1e6, positive(curve(at, "waiting_time_ccdf")), color="#8f6727", linestyle=":",
               label=f"Waiting bytes, {n} calls")
    queue.axvline(b / 1e6, color="#777777", linestyle=":", linewidth=.85)
    queue.axhline(primary, color="#888888", linestyle="-.", linewidth=.85)
    empirical = np.concatenate([curve(at, "shadow_time_ccdf"), curve(above, "shadow_time_ccdf")])
    positive_tail = empirical[empirical > 0]
    q_floor = max(1e-8, min(1e-4, float(positive_tail.min() / 2))) if len(positive_tail) else 1e-5
    queue.set(xlabel="Occupancy threshold (MB)", ylabel="Time fraction above threshold",
              xlim=(0, max(1.05 * b / 1e6, 10)), ylim=(q_floor, 1.15), yscale="log")
    queue.legend(fontsize=6.9, ncol=1, loc="lower left", framealpha=.93)

    aligned = case(summary, "main", f"stress:{tag}", "synchronized")
    times_with_survivors = []
    for row, color, line in [(at, COLORS[0], "-"), (above, COLORS[2], "-"),
                             (aligned, "#8f6727", ":")]:
        tail = curve(row, "delay_ccdf")
        times_with_survivors.extend(d[tail > 0])
        population = row["scenario"]["n"]
        mode = row["scenario"]["mode"]
        delay.plot(d, positive(tail), color=color, linewidth=1.4, linestyle=line,
                   label=f"{population} calls, {mode}")
    delay.set(xlabel="Bottleneck residence delay (s)", ylabel="Delivered fraction above delay",
              xlim=(1e-4, max(0.01, max(times_with_survivors, default=0) * 1.2)),
              ylim=(q_floor, 1.15), xscale="log", yscale="log")
    delay.legend(fontsize=7.1, framealpha=.93)
    for axis in (queue, delay):
        axis.grid(alpha=.22, which="major")
    fig.savefig(destination)
    plt.close(fig)


def write_report_values(summary, config, cac, destination):
    main = "main"
    b = config["link"]["B_q_bytes"]
    c = config["link"]["c_Bps"]
    strict, primary, loose = config["cac"]["epsilons"]
    primary_tag = f"P3@{primary:g}"
    selected = [case(summary, main, f"{primary_tag}:{suffix}") for suffix in ("below", "at", "above")]
    _, at, above = selected
    n = at["scenario"]["n"]
    limits = {(r["policy"], r["epsilon"]): r["nmax"] for r in summary["design"]["dimension"]
              if r["B_q_bytes"] == b}
    macros = {
        "NPeak": limits["P1", None], "NToken": limits["P2", None],
        "NStrict": limits["P3", strict], "NPrimary": n, "NLoose": limits["P3", loose],
        "NEnvelope": limits["envelope", None],
    }

    def delay(row):
        return f"{1000 * metric(row, 'p95_delay_s'):.2f}"

    def count(value):
        return f"{value:,}".replace(",", r"\,")

    boundary_cases = [
        row for row in summary["phases"][main]["scenarios"].values()
        if row["scenario"]["B_q_bytes"] == b and row["scenario"]["mode"] == "independent"
    ]
    boundary_rows = []
    for row in sorted(boundary_cases, key=lambda row: row["scenario"]["n"]):
        counts = row["counts"]
        boundary_rows.append(
            rf"{row['scenario']['n']} & {100 * metric(row, 'utilization'):.2f} & "
            rf"{count(counts['drops'])} & {count(counts['packets'])} & "
            rf"{probability(metric(row, 'loss'))} & {delay(row)} \\"
        )
    macros["BoundaryRows"] = "\n".join(boundary_rows)

    buffers = [case(summary, main, f"buffer:{size}") for size in (14_000_000, 21_000_000, b)]
    buffer_rows = []
    for row in buffers:
        size = row["scenario"]["B_q_bytes"]
        bound = cac.bound(n, size, tagged=True)
        verdict = "Admits" if bound < primary else "Rejects"
        buffer_rows.append(
            rf"{size / 1e6:g} & {size / c:.2f} & {probability(bound)} & "
            rf"{count(row['counts']['drops'])} & {delay(row)} & {verdict} \\"
        )
    macros["BufferRows"] = "\n".join(buffer_rows)
    offered = buffers[-1]["counts"]["packets"]
    if any(row["counts"]["packets"] != offered for row in buffers):
        raise ValueError("The matched buffer scenarios do not have the same exposure.")
    macros["BufferOffered"] = count(offered)
    small_confirm = case(summary, "confirm", "buffer:14000000")
    anchor_confirm = case(summary, "confirm", "primary:at")
    most_waiting = at["metrics"]["max_waiting_bytes"]["max"] / 1e6
    smallest = buffers[0]["scenario"]["B_q_bytes"] / 1e6
    if not any(row["counts"]["drops"] for row in buffers) and most_waiting < smallest:
        buffer_comment = (
            f"The largest measured queue at 28 MB was {most_waiting:.2f} MB. "
            f"The three capacities therefore gave the same measured performance in the paired runs. "
            "The admission rule still certifies only 28 MB at the 1\\% target."
        )
    else:
        buffer_comment = "Read delay alongside loss because delivered-packet delay excludes dropped packets."
    macros["BufferInterpretation"] = (
        f"{buffer_comment} The longer confirmation found {count(small_confirm['counts']['drops'])} "
        f"drops at 14 MB and {count(anchor_confirm['counts']['drops'])} at 28 MB "
        f"over {count(anchor_confirm['counts']['packets'])} offers at each size."
    )
    time_observed = probability(metric(at, "shadow_time_at_B"))
    time_bound = probability(cac.bound(n, b, tagged=False))
    tagged_bound = probability(cac.bound(n, b, tagged=True))
    tagged_observed = probability(metric(at, "tagged_at_B"))
    na = above["scenario"]["n"]
    above_time = probability(metric(above, "shadow_time_at_B"))
    above_bound = probability(cac.bound(na, b, tagged=False))
    macros["QueueInterpretation"] = (
        rf"At {n} calls, unlimited workload exceeds 28 MB for {time_observed}\% of measured time, "
        rf"with a random-time bound of {time_bound}\%. At {na} calls the corresponding values "
        rf"are {above_time}\% and {above_bound}\%. At the {n}-call boundary the arrival-weighted "
        rf"virtual exceedance is {tagged_observed}\%, and the analytical packet bound is "
        rf"{tagged_bound}\%. Actual bottleneck drops are shown in Table~1."
    )
    stress_tag = f"stress:P3@{loose:g}"
    independent = case(summary, main, stress_tag)
    aligned = case(summary, main, stress_tag, "synchronized")
    long_aligned = case(summary, "confirm", stress_tag, "synchronized")
    stress_n = aligned["scenario"]["n"]
    primary_stress = case(summary, main, f"stress:{primary_tag}", "synchronized")
    primary_metric = primary_stress["metrics"]["loss"]
    primary_observed = primary_metric["mean"]
    primary_bound = cac.bound(n, b, tagged=True)
    stress_metric = aligned["metrics"]["loss"]

    def interval(stats):
        if stats["lo"] is None:
            return ""
        return rf" (95\% interval {probability(stats['lo'])}--{probability(stats['hi'])}\%)"

    relation = "above" if primary_observed > primary_bound else "below"
    targets = ""
    if primary_observed < primary and stress_metric["mean"] < loose:
        targets = " Both estimates were below their nominal targets. "
    macros["StressInterpretation"] = (
        rf"At {stress_n} calls the independent runs lost {probability(metric(independent, 'loss'))}\% "
        rf"of offered packets, and the synchronized runs lost {probability(stress_metric['mean'])}\%"
        rf"{interval(stress_metric)}. "
        rf"The longer synchronized runs lost {probability(metric(long_aligned, 'loss'))}\%. "
        rf"At {n} calls, synchronization gave {probability(primary_observed)}\% loss"
        rf"{interval(primary_metric)}, {relation} the {probability(primary_bound)}\% bound "
        rf"derived for independent calls.{targets} "
        "The tested P1 and P2 limits satisfy the packet-envelope check under either phasing."
    )
    calibration = summary["calibration"]
    macros["CalMean"], macros["CalPeak"] = calibration_report(calibration)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for key, value in macros.items():
            handle.write(f"\\newcommand{{\\{key}}}{{{value}}}\n")


def calibration_report(calibration):
    runs = calibration["runs"]
    mean = np.mean([run["shaped_Bps"] for run in runs]) * 8e-6
    peak = max(w["completion_peak_Bps"] for run in runs for w in run["windows"]
               if w["window_s"] == 0.1) * 8e-6
    return f"{mean:.3f}", f"{peak:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "study.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figure")
    args = parser.parse_args()
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not summary["phases"]["main"]["scenarios"]:
        raise ValueError("Complete the simulation phases before rendering the report.")
    shaper = config["shaper"]
    cac = CAC(config["link"]["c_Bps"], shaper["rho"], shaper["b"], shaper["mu"],
              summary["design"]["parameters"]["L_max_bytes"], config["cac"]["delta_s"])
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    admission(summary["design"], config, args.output / "admission.pdf")
    queue_and_delay(summary, config, cac, args.output / "queue-and-delay.pdf")
    write_report_values(summary, config, cac, args.output / "report-values.tex")


if __name__ == "__main__":
    main()
