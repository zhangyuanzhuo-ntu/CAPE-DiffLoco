# CAPE-DiffLoco

**When does predicting foot contact help blind quadruped control?**

CAPE stands for **Contact-Aware Predictive Embedding**. A recurrent network estimates which feet are loaded now and predicts contact, load and slip at five offsets. The controller can use this information to decide where to send effort when a command takes effect.

[Project page](https://cape-difflocomotion.aheadmacaron1.chatgpt.site/) · [Failure cases](#failure-cases)

[Experiment logs](results/timing-logs.zip) · [Seed means](results/seed_summary.csv) · [Model equations](docs/method_equations.md) · [Whole-body task interface](docs/ISAAC_LAB_INTEGRATION.md)

![Joint policy and differentiable model](results/architecture.svg)

## Failure cases

These three Unitree Go1 trials show how a climb can stall or a loss of balance can turn into a fall. [Watch the full clips on the project page](https://cape-difflocomotion.aheadmacaron1.chatgpt.site/#failures).

| Stalled stair ascent | Rollover in tall grass | Sideways fall on metal stairs |
| --- | --- | --- |
| [![Go1 struggles to clear the first steps and slides back onto the landing.](media/failures/stair-slip.gif)](https://cape-difflocomotion.aheadmacaron1.chatgpt.site/media/failures/stair-slip.mp4) | [![Go1 pitches forward and rolls onto its back in tall grass.](media/failures/grass-rollover.gif)](https://cape-difflocomotion.aheadmacaron1.chatgpt.site/media/failures/grass-rollover.mp4) | [![Go1 loses its balance while climbing and falls against the wall to its right.](media/failures/stair-fall.gif)](https://cape-difflocomotion.aheadmacaron1.chatgpt.site/media/failures/stair-fall.mp4) |
| Go1 struggles to clear the first steps and slides back onto the landing. | Go1 pitches forward and rolls onto its back in tall grass. | Go1 loses its balance while climbing and falls against the wall to its right. |
| [Full MP4 · 13 s](media/failures/stair-slip.mp4) | [Full MP4 · 7 s with replay](media/failures/grass-rollover.mp4) | [Full MP4 · 7 s](media/failures/stair-fall.mp4) |

The clips illustrate individual field trials. The reduced-model benchmark below measures command tracking and cannot estimate a real-world fall rate.

## What we measured

A two-state simulator integrates forward speed and yaw rate under delayed forces on four feet. Gait and disturbances are generated independently of the actions. The speed controller is fixed. We train a contact predictor, then change the time index used for force allocation. All numbers here describe **this reduced model**. The 12-joint research controller above is a separate implementation.

| Command delay | Current RMSE (m/s) | Forecast at +50 ms (m/s) | Lower error |
|---:|---:|---:|---|
| 0 ms | 0.11213 | 0.12066 | Current |
| 10 ms | 0.11851 | 0.12320 | Current |
| 30 ms | 0.13208 | 0.13098 | Forecast |
| 50 ms | 0.14710 | 0.14166 | Forecast |
| 80 ms | 0.17301 | 0.16309 | Forecast |

At 50 ms, the paired change is **−5.44 ± 0.37 mm/s** (mean ± sample SD across five seeds). Yaw RMSE falls from 0.21471 to 0.20750 rad/s. Switching the forecast network back to its present head yields 0.14704 m/s. The privileged preview comparator sees actual traction at execution and reaches 0.14069 m/s.

![Horizon and delay interventions](results/delay.svg)

### Reward and command tracking

![Learning curves across five seeds](results/learning.svg)
![Six one-second commands, first held-out episode](results/tracking.svg)

The predictor is trained on 76,800 sampled windows per run. The plots score closed-loop behavior at fixed checkpoints. They do not compare PPO sample efficiency or robot training time.

### What changes at a transition?

At +50 ms the change F1 is 0.899 outside forced-gap windows and 0.484 within them. The slip factor contributes less than 0.01 mm/s after load weighting. A five-tick warning leaves zero extra margin if end-to-end latency is also five ticks.

![Contact-state accuracy and change detection](results/transitions.svg)
![Event warnings calibrated on a validation split](results/warnings.svg)

### What can alignment guarantee?

A separate finite-difference check uses 256 local geometries and known support. Reversing stance and swing leaves the aligned forward state unchanged and reduces gradient cosine similarity from 1 to 0. This is a controlled numerical check on a shared local model.

![Jacobian comparison](results/gradient.svg)

## Reproduce on CPU

Use Python 3.12 and PyTorch 2.6.0 for the recorded setup. Run from this directory.

```bash
python -m pip install -e . pytest
python -m pytest -q
python scripts/benchmark.py
python scripts/warnings_eval.py
python scripts/gradient_probe.py
python scripts/figures.py
```

To regenerate only the figures from the recorded CSVs, use a fresh checkout and run the following after installation.

```bash
python -m zipfile -e results/timing-logs.zip outputs
python scripts/figures.py
```

Outputs include PDF, SVG, PNG and a seed summary. The [data dictionary](docs/REPRODUCIBILITY.md) specifies sampling, timing and units. [Evaluation design](docs/experiment_protocol.md) explains how to separate falls from other outcomes.

## Joint-policy implementation

`src/cape_diffloco/control.py` contains the event bottleneck, actor, PD force path, short-horizon gradients, GAE and clipped updates. The [bridge](scripts/bridge.py) takes a task factory so that observation order, sensor frames and robot assets stay explicit. Run the tensor fixture to test plumbing, including resets, checkpoint loading and evaluation.

```bash
python scripts/bridge.py --factory fixture:make --iterations 3 --out outputs/fixture
python scripts/eval_sim.py --factory fixture:make --checkpoint outputs/fixture/latest.pt --iterations 15 --out outputs/fixture
```

Available modes are `forecast`, `current`, `actor_only`, `gate_only`, `history`, `successor`, `fixed` and `ppo`. The fixture has no robot physics. A compatible external Isaac Lab task and state reader are required for whole-body experiments. No Go1 control weights or robot command transport are distributed. The original smoke test and legacy export path remain separate for backwards compatibility.

The state-alignment design builds on [Song, Kim and Scaramuzza](https://proceedings.mlr.press/v270/song25a.html). The successor control is a matched joint-prediction task, distinct from a full [HIM](https://proceedings.iclr.cc/paper_files/paper/2024/hash/3c6bd2021c10462c5164638d22f3d5d8-Abstract-Conference.html) reproduction.
