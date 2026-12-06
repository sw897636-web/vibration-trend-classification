# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sw897636-web/vibration-trend-classification/rank.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sw897636-web/vibration-trend-classification/reward.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun bounty](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): classify a vibration time series into one of five trend labels and estimate the onset time of the change.

## Labels

- `sustained_rise` — the level rises steadily after onset
- `step_stable` — a single step to a new stable level
- `spike_recovery` — a sharp excursion that returns toward the earlier baseline
- `no_change` — no sustained departure from baseline
- `insufficient_data` — too few readings / too short a span / a departure only at the very end (rules A, B, C)

## Run

Python 3.13, standard library only. Reads JSON-lines from `MAKEFUN_INPUT_DIR`, writes one JSON line per case to `MAKEFUN_OUTPUT_DIR`:

```bash
MAKEFUN_INPUT_DIR=./in MAKEFUN_OUTPUT_DIR=./out python3 main.py
```

Each input case is `{"timestamps": [...], "values": [...]}`; each output is `{"label": "...", "onset_time": <number|null>}`.

## How it works

- **Floor separation**: readings from inactive periods (a bottom cluster far below the rest) and isolated sensor glitches are separated from active readings using a global gap split plus a local-level test.
- **Baseline**: the modal level of a wide rolling 75th-percentile track over the first half of the series, with a guard that falls back to the early level when the series departs early (e.g. a rise in two stages).
- **Departure**: the rolling track crosses baseline x 1.15 and stays up (three quarters of the next 60 readings above baseline x 1.10, no return to baseline for 3 readings in a row, and the level must be new — a level already reached and abandoned earlier is a recurring cycle, not a departure).
- **Spike test**: an elevated run peaking at least 40% above baseline whose level right after the run falls back both below baseline x 1.40 and below 80% of the run's peak (so a noisy step chopped into runs is not mistaken for a spike).
- **Onset**: a hybrid of the first threshold crossing and a local two-piece fit around the departure; step vs. rise is decided by post-onset growth.
- **Confirmation**: at least 6 pre-onset readings spanning 10 days, at least 14 days of post-onset data, and at least 15 active readings (rules A/B/C).

## Results

- Public dev examples: **8/8, score 100/100** (`grade-local`, kit `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`).
- Robustness checks (synthetic): 17/17 — linear and two-stage rises, abrupt/ramp/gap-crossing steps, spikes with and without a gap after, flat/drift/restart/cycle no-change cases, two operating levels, and rules A/B/C.
- Performance: two synthetic 30,000-reading cases run in ~0.5 s each, inside the 1.2 s per-case cap.
