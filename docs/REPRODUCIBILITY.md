# Reproducing the timing study

Run the commands in the repository README. The archived CSVs are original output from the reduced CPU experiment. Extract into a clean output directory to avoid mixing experiment versions.

| File | Sampling unit | Meaning |
|---|---|---|
| learning.csv | seed, update | Checkpoints at 0 and every 40 updates. train_s times optimizer work and minibatch sampling only. windows counts repeated draws. |
| episodes.csv | method, seed, k, delay, episode | vx and yaw are episode RMSE in m/s and rad/s. reward is mean per step. k and delay are 10 ms ticks. |
| traces.csv | seed, method, tick | Episode 0, delay 5. Raw command and post-step response, reward. |
| events.csv | seed, tick | Forecast, episode 0, front-left foot. p0–p5 are contact probabilities at issue time. gate is the fifth-offset product. |
| prediction.csv | seed, k, subset, method | Changes and alarms use endpoint disagreement with the true current bit. Brier is mean squared contact probability error. |
| warnings.csv | seed, episode, foot, switch tick | First threshold crossing in preceding 50 ms. Zero means miss. Threshold and per-window false rate are per trained model. |
| gradient.csv | local case, gate | Cosine and relative error for the flattened 3×12 velocity Jacobian. |

The 48 training trajectories per seed use generator seeds 100–104. The validation and test generators use 3731 and 8731 respectively. Each test set has 12 six-second sequences. The 32-unit GRU and 72 readouts have 7,176 weights and biases. Adam uses 0.004, batch size 128 and 600 steps. All runs use one CPU thread. Times vary with hardware and scheduling. Current ran first in each pair.

Take one mean over episodes for each trained seed, then compute sample SD over the five means. Keep methods paired. Fixed comparators repeat identical rows across seeds. Forecast and Readout k=5 are the same intervention and must not be pooled as independent runs. Hold uses true contact persistence. Preview knows realized attenuation at execution. Contact uses predicted contact alone and NoSlip retains predicted contact and load. Readout changes only the selected head. The Current training target is broadcast to all heads so column k=5 here still estimates the present.

The gait generator exposes noisy phase, cosine, load and slip proxies. This optimistic information model cannot predict unannounced exogenous events reliably. Neither scores nor model checkpoints from this benchmark describe a 12-DoF policy.
