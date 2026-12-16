# From prediction to effort

The GRU reads ten frames. The output has six offsets, four feet and three channels. Head zero estimates current conditions. Heads one through five forecast 10 to 50 ms ahead. The actor sees a learned 16-component projection of all 72 sigmoid values. Training targets are masked at episode boundaries.

- Contact c labels normal force over 5 N.
- Load b clips twice normal force divided by weight to [0,1].
- Slip s marks contact with tangential speed over 0.2 m/s.
- Gate G = c b (1 − s) is a weighting heuristic. The local one-tick surrogate uses head 1. The timing benchmark reads head 5 or sweeps head index.

The mapper solves (J Jᵀ + 0.001 I) f = J τ. The controller negates this motor-side force to obtain the quasi-static ground reaction, applying G exactly once. Alignment returns detached simulator state plus 0.9 times the difference between the surrogate and its detached copy. The multiplier acts on both the policy and gate paths. The segment cost sums planar squared error, half squared yaw error, 0.02 times mean squared action and 0.0001 times mean squared torque. It has no unconditional support penalty.

The independent timing simulator uses a fixed force allocator. Reward is exp(−4 e_v²) + 0.5 exp(−4 e_w²) − 0.02 Σ(U_i/31)². Only event BCE trains that experiment. The reward evaluates the resulting feedback controller.
