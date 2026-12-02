# vibration-trend

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/GENTLE-GIANT-18/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/GENTLE-GIANT-18/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classifies a vibration-amplitude series into `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and estimates the change onset time when there is one. Pure Python 3 standard library, no dependencies.

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs python3 main.py
```

Each `<id>.in` (one UTF-8 JSON line with `timestamps` and `values`) produces a matching `<id>.out` (one UTF-8 JSON line with `label` and `onset_time`).

## How it works

All fitting is done in log space, where multiplicative changes are additive.

1. **Floor split** — inactive periods log low floor readings. The lowest large log-gap (≥1.4×) whose lower cluster is really low in absolute terms (median ≤ 0.3) and either interleaved with the active readings or confined to a short active span is treated as the floor and excluded. A small upper cluster is allowed (rules A/B are exactly the mostly-inactive cases) but only with a very low lower cluster and a wide gap, so a lone glitch on a low baseline cannot discard the whole baseline.
2. **Rules A/B** — fewer than 15 active readings, or an active span under 14 days, is `insufficient_data`, regardless of shape.
3. **Deglitch** — a reading far from both neighbouring medians is dropped, unless an immediate neighbour is also off in the same direction (a short spike is a run, a glitch is isolated). A genuine step is never dropped because the two sides disagree across it.
4. **Departure detection** — two complementary triggers: a global change-point gate (flat-before + step/line-after vs a single drift line) and a sequential locator that fires at the first bin to leave the band it was just in (threshold: max(0.20 log, twice the detrended pre-window spread), confirmed by ≥3 of the next 6 readings being elevated). The locator catches short spikes the variance gate is blind to; the gate catches slow rises.
5. **Onset refinement** — a Huber-cost grid search over step / short-ramp / rising-line transitions on the raw fitted readings near the candidate, plus back-extrapolation of the post-onset line to the pre level when the full post period keeps climbing (a gradual rise is detected late).
6. **Rule C** — a coherent 2–5 reading elevation at the very end, spanning under 7 days from the bracketing midpoint, that is not a decaying transient and not a return to an earlier high regime, is `insufficient_data`.
7. **Shape** — a peak followed by a sustained return toward the old level is a spike; a level that keeps climbing through the end is a rise; otherwise it is a step.

## Tests

- **8/8 public dev examples** pass with the kit's own checker.
- **~78/100 on 300 synthetic stress cases** (three seeds, generator mimicking the brief: all five labels, rules A/B/C, floor stretches, glitches, restart transients, two operating levels, sampling gaps, daily/weekly cycles, heavy-tailed and correlated noise). Per label: no_change 92%, insufficient_data 88%, step_stable 83%, spike_recovery 75%, sustained_rise 45% — the rise-onset kink of a slow rise is the hardest part to pin within the ±4-day tolerance.
- **Timing:** a 30,000-reading case runs in 0.14–0.22 s (cap 1.2 s per case), including a dense spike and a dense step case.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
