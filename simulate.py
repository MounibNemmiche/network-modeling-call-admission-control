"""Request admission for ongoing calls and optionally simulate the admitted calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bottleneck import merge_calls, simulate as simulate_link
from cac import CAC
from shaper import simulate as simulate_shaper
from source import fit, generate

ROOT = Path(__file__).resolve().parent


def write_trace(path, arrivals, times, mask):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# call_id packet_id time_s length_B\n")
        for call, packet, time, length in zip(
            arrivals["call_ids"][mask], arrivals["ids"][mask], times[mask],
            arrivals["lengths"][mask], strict=True,
        ):
            handle.write(f"{call:d} {packet:d} {time:.17g} {length:d}\n")


def run_admitted(model, shaper, link, capacity, admitted, duration, seed, trace_dir):
    calls = []
    upstream = {"generated": 0, "tbf_drops": 0, "lbf_drops": 0}
    for call_id in range(1, admitted + 1):
        stream = np.random.SeedSequence([seed, 40, 0, call_id])
        trace = generate(model, duration, stream)
        shaped = simulate_shaper(trace["times"], trace["lengths"], trace["ids"], shaper)
        sent = shaped["drop"] == 0
        upstream["generated"] += len(sent)
        upstream["tbf_drops"] += int(np.count_nonzero(shaped["drop"] == 1))
        upstream["lbf_drops"] += int(np.count_nonzero(shaped["drop"] == 2))
        calls.append({
            "times": shaped["completion"][sent],
            "ids": trace["ids"][sent],
            "lengths": trace["lengths"][sent],
            "generated": trace["times"][sent],
        })
    arrivals = merge_calls(calls)
    outcome = simulate_link(arrivals, link, capacity)
    delivered = ~outcome["drop"]
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        write_trace(trace_dir / "input_trace.txt", arrivals, arrivals["times"],
                    np.ones(len(delivered), dtype=bool))
        write_trace(trace_dir / "bottleneck_trace.txt", arrivals, outcome["completion"], delivered)
    return {
        **upstream,
        "generation_s": duration,
        "offered_including_shaper_drain": len(delivered),
        "link_drops": int(np.count_nonzero(outcome["drop"])),
        "delivered_including_drain": int(np.count_nonzero(delivered)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "study.json")
    parser.add_argument("--policy", choices=("P1", "P2", "P3"), default="P3")
    population = parser.add_mutually_exclusive_group(required=True)
    population.add_argument("--active", type=int, help="Test one new call at this active population")
    population.add_argument("--requested", type=int, help="Request this many calls from an empty link")
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--buffer-bytes", type=int)
    parser.add_argument("--duration", type=float, help="Simulate this many source seconds and drain")
    parser.add_argument("--trace-dir", type=Path)
    args = parser.parse_args()
    if args.active is not None and (args.active < 0 or args.duration is not None):
        parser.error("--active needs a nonnegative population and only evaluates admission")
    if args.requested is not None and args.requested < 0:
        parser.error("--requested must be nonnegative")
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be positive and finite")
    if args.trace_dir is not None and args.duration is None:
        parser.error("--trace-dir requires --duration")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    shaper = config["shaper"]
    c = config["link"]["c_Bps"]
    buffer = config["link"]["B_q_bytes"] if args.buffer_bytes is None else args.buffer_bytes
    epsilon = args.epsilon
    if args.policy == "P3" and epsilon is None:
        epsilon = config["cac"]["primary_epsilon"]
    if args.policy != "P3" and epsilon is not None:
        parser.error("--epsilon applies to P3")
    model = fit(args.config.resolve().parent / config["fitting"])
    cac = CAC(c, shaper["rho"], shaper["b"], shaper["mu"], int(model.sizes.max()),
              config["cac"]["delta_s"])
    if args.active is not None:
        output = cac.admit(args.policy, args.active + 1, buffer, epsilon)
        output["active_before_request"] = args.active
    else:
        limit = cac.max_population(args.policy, buffer, epsilon)
        admitted = min(args.requested, limit)
        output = {
            "policy": args.policy, "requested": args.requested, "admitted": admitted,
            "rejected": args.requested - admitted, "maximum": limit,
        }
        if args.duration is not None:
            output["simulation"] = run_admitted(
                model, shaper, c, buffer, admitted, args.duration, config["master_seed"], args.trace_dir,
            )
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
