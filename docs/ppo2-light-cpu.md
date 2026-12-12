# PPO-2 sampled CPU benchmark · 12 December 2026

**Timing ranges overlap. Keep current/prepared pending full validation.**

At `bc35795`, P played two endgames in 5.266 s using the current collector.
The six moves produced 1,392 decisions per pass. The journals occupied 177,841
bytes. Two preparation workers used prefetch four and a 2 GiB vector cache.
The network kept its 16-row shape throughout. See the [raw results](ppo2-light-cpu.json)
and [reproduction commands](ppo2-runpod.md#local-smoke-test).

The first pair favored prepared by 0.145 s and the second favored compressed
by 0.585 s. Sizes 8 and 16 both processed the same six-move group, so these
timings cannot select a microbatch size for a 128-move update. All 215 gradient
tensors passed at both steps for all seven settings. The maximum absolute
gradient difference was 7.15e-7. The largest frozen ratio error was 8.88e-16.
The second step had 75 ratios outside the clip interval and 29 clipped terms
for every setting.

## Paired repeats

| Trainer | Median s | Range s | Cold pass s | Warm pass s |
|---|---:|---:|---:|---:|
| prepared | 5.606 | 5.553–5.659 | 2.826 | 2.780 |
| compressed-8 | 5.386 | 4.968–5.804 | 3.020 | 2.223 |

## Raw timings

Screen rows select the challenger and are excluded from medians.

| Trial | s | moves/s | Hits | Evictions | Peak cache MiB | Frozen error | Max gradient Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| screen-prepared | 5.639 | 2.13 | 6 | 0 | — | 8.9e-16 | 0 |
| screen-compressed-1 | 6.213 | 1.93 | 6 | 0 | 0.487 | 8.9e-16 | 0 |
| screen-compressed-2 | 5.193 | 2.31 | 6 | 0 | 0.487 | 8.9e-16 | 3.6e-07 |
| screen-compressed-4 | 5.090 | 2.36 | 6 | 0 | 0.487 | 8.9e-16 | 4.9e-07 |
| screen-compressed-8 | 4.963 | 2.42 | 6 | 0 | 0.487 | 8.9e-16 | 7.2e-07 |
| screen-compressed-16 | 5.037 | 2.38 | 6 | 0 | 0.487 | 8.9e-16 | 7.2e-07 |
| screen-dense-8 | 4.995 | 2.40 | 6 | 0 | 4.161 | 8.9e-16 | 7.2e-07 |
| pair-001-prepared | 5.659 | 2.12 | 6 | 0 | — | 8.9e-16 | 0 |
| pair-001-compressed-8 | 5.804 | 2.07 | 6 | 0 | 0.487 | 8.9e-16 | 7.2e-07 |
| pair-002-compressed-8 | 4.968 | 2.42 | 6 | 0 | 0.487 | 8.9e-16 | 7.2e-07 |
| pair-002-prepared | 5.553 | 2.16 | 6 | 0 | — | 8.9e-16 | 0 |

## Screen profiles

Seconds across both instrumented updates. Preparation and exposed wait are cold-pass values. Worker time may overlap replay. Prepared runs synchronously.

| Trainer | Prep | Wait | Replay | Backward | Adam |
|---|---:|---:|---:|---:|---:|
| prepared | 0.031 | 0.031 | 1.922 | 3.229 | 0.022 |
| compressed-1 | 0.041 | 0.537 | 2.304 | 3.156 | 0.023 |
| compressed-2 | 0.039 | 0.571 | 1.869 | 2.544 | 0.023 |
| compressed-4 | 0.038 | 0.553 | 1.917 | 2.574 | 0.023 |
| compressed-8 | 0.038 | 0.560 | 1.778 | 2.418 | 0.023 |
| compressed-16 | 0.038 | 0.560 | 1.775 | 2.439 | 0.023 |
| dense-8 | 0.039 | 0.558 | 1.787 | 2.393 | 0.023 |

Peak owner RSS 3105.5 MiB, process tree unavailable. VRAM allocated unavailable, reserved unavailable. GPU utilization unavailable.

## Costs and limits

- prepared estimated 0.20 MiB for 6 moves.
- compressed-1 estimated 0.49 MiB for 6 moves.
- compressed-2 estimated 0.49 MiB for 6 moves.
- compressed-4 estimated 0.49 MiB for 6 moves.
- compressed-8 estimated 0.49 MiB for 6 moves.
- compressed-16 estimated 0.49 MiB for 6 moves.
- dense-8 estimated 4.16 MiB for 6 moves.

Working sets extrapolate sampled plan bytes, excluding journals and in-flight buffers. Prepared counts payload only. Sizes above the sample length use one partial group.

No production projection from fixtures, incomplete pairs or interrupted collection.

Checkpoint overhead unmeasured and excluded (2 writes for this move count). The four-hour goal allows 1,440 s per rollout. Linear scaling repeats pool startup and assumes fixed game lengths and sample cache hit rates. Full-rollout evictions can erase warm gains.

Times include pool startup and shutdown. Verification, loading, journal checks and checkpointing are excluded. Profiles include instrumentation. JSON null and — mean unavailable. Linux tree RSS is sampled and can double-count shared pages. GPU utilization is device-wide.

Both sampled updates checked in the screen against serial decisions, losses, clipping, gradients, parameters and Adam state. Frozen limit 1e-6, tensor atol 1e-6 and rtol 1e-5. Repeats recheck losses and counts. Full acceptance remains pending.

## Separate 48-endgame collector check

Both schedules matched all ordered traces and outcomes for 144 real moves.
The two prior 48-game journals also matched these fresh CPU fixtures. In each
set, sampling the first 128 shuffled moves covered all 48 games and produced
the same targets. This check exercised sampling only. The timed updates above
used six moves.

| Schedule | Collector s | Moves/s | Mean rows of 16 | Last 16 games s |
|---|---:|---:|---:|---:|
| Current | 16.077 | 8.957 | 11.814 | 0.225 |
| Scaled | 13.836 | 10.407 | 15.883 | 0.162 |

These single trials use the collector's worker wall clock and the span between
the 32nd and 48th completion timestamps. The short endgames give no estimate
for the cost of 48 standard-start games. The original journals and P matched
their pre-work SHA-256 values after replay.
