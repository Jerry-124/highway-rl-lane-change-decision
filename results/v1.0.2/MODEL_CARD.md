# Paired Maskable PPO study

## Question and protocol

Does changing the reward improve the fraction of strict passes completed
without reducing the number of completed passes per episode? How much
additional benefit does the learned policy show over fixed rules?

- Train six Maskable PPO policies from scratch, crossing seeds 41, 73 and
  113 with two reward settings. Use a single CPU environment, 16,384 steps,
  256-step rollouts, 64-sample batches, eight epochs, a 0.001 learning
  rate and a 0.01 entropy coefficient per run. The policy and value networks
  each have two hidden layers of 256 units. Use the final weights of every
  run with deterministic inference. There is no best-seed selection.
- Use common traffic seeds, 4 lanes, 25 surrounding vehicles, 40 seconds,
  a 3 s rear TTC threshold, the reachability check and a 30 m/s preparation
  speed. Keep the original 8-decision cooldown, 8-decision deadline and
  strict clearance of more than 5 m. Training uses the same longitudinal
  controller and masks in both arms.
- Evaluate all nine policies on the previously inspected test scenarios
  (9000–9099) and an additional confirmation set (11000–11099). There are
  1,800 rollouts over 200 distinct traffic seeds. Each policy faces the
  same 100 initial scenes within each set. Subsequent traffic may diverge
  with ego actions. Use the original reward coefficients for evaluation.
  Score successful events directly, independent of reward magnitude.
- The six [SB3 evaluation checkpoints](../../models/v1.0.2) retain actor
  and critic weights. Adam moments were cleared on export. For exact
  optimizer state, keep the full training output under `logs/paired`.
  The [protocol](protocol.json) includes model SHA-256 hashes, dependencies,
  seed ranges and settings. The original v1.0.0 checkpoint remains unchanged.

## Policy inputs and comparisons

The `decision_features=true` option supplies 15 normalized features and three
mask flags. Seven describe whether and how strongly the ego is blocked, time
left in the pass window, speed differences, front gap and estimated free
progress beyond the pass line. Each adjacent lane adds four features for
forward gap, relative leader speed, projected room after accounting for
desired headway and rear clearance under constant relative speed. Estimates
use current simulator information only. The input can see lane neighbours
beyond the nearest ten vehicles of the original observation.

| Policy | Decision rule or training reward | Inputs |
|---|---|---|
| `mask-priority` | First available of right, left, keep | Mask only |
| `margin-priority` | When blocked, prefer the available side with greatest estimated margin, right on ties | Same 18 values as new PPO |
| `maskable-ppo` | Frozen v1.0.0 model with predictive settings | Original 53 values |
| `legacy_*` | Train from scratch with the original reward | 18 values |
| `outcome_*` | Train from scratch with the outcome reward | 18 values |

The matched legacy arm isolates the reward package from the observation
change. The old checkpoint also differs in training history. The
traffic-aware rule uses the same engineered information and tests whether
a learned policy adds value beyond that information.

### Outcome reward

A completed pass receives +6, expiry receives −3, a valid lane-change
request costs 0.15 and an unblocked change costs another 2. The normalized
speed weight falls from 1.1 to 0.5. The right-lane preference, blocked-keep
penalty and original congestion-scaled bonus are disabled. The collision
penalty remains −25 and the headway penalty remains −0.5. Crashes,
interruptions and other outcomes do not earn a pass bonus.

## Evidence and uncertainty

[Run totals](runs.csv) and [episode records](episodes.csv) include the three
training seeds separately. Pooled success is total passes divided by total
attempts. Volume is the number of passes per episode. Compare both because
a policy can raise the ratio by attempting fewer passes. Expiry counts only
the eight-step timeout. A crash or episode end can also interrupt a pass.

[Paired differences](paired.csv) subtract each comparator from the new arm.
The 95% percentile intervals use 5,000 bootstrap draws. Each draw resamples
training seeds and traffic seeds independently, preserving the pairing
between arms and reusing the same traffic draw across training seeds.
A deterministic comparator has one record per traffic seed and is held
fixed across training-seed draws. Intervals are exploratory, with only
three training seeds and no multiplicity adjustment. Sparse crash counts
cannot establish a safety advantage.

### What changed on confirmation

The new arm made 498 attempts versus 570 for the matched legacy arm across
300 episodes per arm. Expiries fell from 247 to 184 and successes fell
from 317 to 308. The success fraction rose from 55.61% to 61.85%. The
change in completed passes per 100 episodes was −3.0 (95% interval −11.3
to +6.0). Average speed was 23.94 m/s for the new arm and 24.00 m/s for
the legacy arm. Both recorded zero collisions on confirmation. On the
previous test set, collisions numbered 6/300 and 5/300 respectively.

Relative to the traffic-aware margin rule the confirmation success fraction
increased by 7.72 percentage points, with an interval of +3.61 to +13.11.
The simpler mask-priority rule completed 108 passes in 100 episodes at
63.16%. The new policy does not consistently beat this comparator or
the frozen PPO. No default policy has been replaced.

![Paired effects by comparator](paired.png)

## Reproduction

From the repository root after installation, evaluate the supplied weights
and rebuild the tables in `results/paired_reproduction`.

```bash
python -m highway_rl.study evaluate --models models/v1.0.2 --workers 3
python -m highway_rl.study report
python scripts/plot_study.py results/paired_reproduction
```

To train and evaluate all six models and the comparators in a separate run,
use the following command. Reduce the worker count to limit CPU and memory.
Differences in software or hardware may change the trained weights.

```bash
python -m highway_rl.study all --workers 3 --work logs/fresh --models logs/fresh/models --output results/fresh
```

The original policy uses the default observation. New checkpoints require
`decision_features=true`. A single-seed example follows.

```bash
python -m highway_rl.evaluate --algorithm maskable-ppo --model-path models/v1.0.2/outcome_41.zip --split confirmation --output-dir results/replay_41 --set decision_features=true shield_rear_ttc=3 check_pass_window=true prepare_speed=30
```

These models support simulation research only. The tests use one simulator,
one traffic distribution and a deterministic longitudinal controller. They
provide no validation of perception, physical vehicle behavior or deployment.
