# HW3 - Call Admission Control

The simulator feeds independently generated, individually shaped calls into a shared FIFO. Run it with [`simulate.py`](simulate.py). The admission policies are in [`cac.py`](cac.py), and the shared bottleneck link is in [`bottleneck.py`](bottleneck.py). The simulator uses simulated seconds and original IP bytes.

## Set up and run the simulator

Use Python 3.12 and run these commands from the repository root or the `simulator/` folder in the submission ZIP. The second command checks the Python files before running the simulator.

```sh
python -m pip install -r requirements.txt
python -m compileall -q -l .
python simulate.py --policy P3 --requested 2 --duration 30 --trace-dir replay
```

This example admits two calls, simulates 30 seconds of source traffic, and writes `input_trace.txt` and `bottleneck_trace.txt` to `replay/`. The files match the traces in [`examples/`](examples/). Each row contains `call_id packet_id time_s length_B`. Input times are arrivals at the bottleneck after shaping. Output times are successful bottleneck completions, including drainage after generation stops.

To check an admission decision by itself, request a ninth call when eight are already active at a 1% loss target. The output reports `"admitted": false`.

```sh
python simulate.py --policy P3 --active 8 --epsilon 0.01
```

## Reproduce the main experiments

[`config/study.json`](config/study.json) contains the study settings. It specifies the fitted input, Homework 2 shaper, link capacity, buffer sizes, loss targets, seed, warm-up, measurement duration, and replication counts. The fitted input is included at [`data/fitting/packets.csv`](data/fitting/packets.csv).

The smoke configuration runs one short replication per phase. It exercises the runner without changing the shipped study results.

```sh
python experiments.py --config examples/smoke.json --output smoke-results
```

To rerun the full study and generate its figures in new folders, run

```sh
python experiments.py --config config/study.json --output reproduced --resume
python make_figures.py --results reproduced --output reproduced-figures
```

The full run writes `dimension.csv`, `summary.json`, `curves.csv`, and the per-replication results to `reproduced/`. If interrupted, rerun the first command to continue. To redraw the figures directly from the saved numerical results, run

```sh
python make_figures.py --results results --output figure
```

## Run the tests (optional)

Run these commands from the same folder as `simulate.py`. The first installs the testing tools. The second runs the simulator checks.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

A standalone copy should report `68 passed, 2 skipped`. The two skipped tests need the earlier homework folders.
