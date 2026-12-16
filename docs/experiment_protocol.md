# What each comparison identifies

Compare Current and Forecast under paired initialization, identical ten-frame histories and equal minibatches. Read heads 0–5 from one frozen forecast network to isolate consumption of future information. Sweep delays 0, 1, 3, 5 and 8 ticks. Measure state accuracy, change F1, lead at validation-calibrated false alarm rates and the fraction with strictly positive lead after delay. Gaps are exogenous. The gap subset includes windows spanning a gap or its release tick.

Whole-body attribution requires a separate task. Hold observations, budgets, commands, actuator map and training distribution fixed. Use one mixed-terrain checkpoint per seed and method. Keep the task reward identical across all methods. Compare actor_only and gate_only with forecast and a separately trained current model. Legacy architectures have different observation conventions. History and successor are internal controls, not third-party reproductions.

For field trials define start and end markers, timeout, corridor, velocity, terrain dimensions, policy hash, operator, power state and exclusion rules before evaluation. Randomize method order within start blocks. Save monotonic sensor and actuation timestamps. Separate training seeds from repeated trials.

Use scripts/collect_real_log.py --input trials.jsonl --out trials.csv for existing annotations. Fields are scenario, method, trial_id, source and outcome. Allowed primary outcomes are success, fall, timeout, exit and intervention. Use scripts/analyze_logs.py --input trials.csv --out summary.csv. Neither command connects to a robot. Do not derive falls from the success complement.
