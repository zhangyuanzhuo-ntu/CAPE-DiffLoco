# Connecting a vector task

The bridge accepts a Python factory with signature make(cfg). The factory launches the local simulation application and environment and returns IsaacQuadrupedAdapter(env, read_state). The adapter uses reset() returning observation and info, then step(u) returning observation, reward, terminated, truncated and info. The factory owns simulator lifecycle, asset configuration, action order, task reward and sensor synchronization. The provided fixture implements this contract on CPU. Do not pass its checkpoint to hardware.

| Frame key | Shape after batch | Required convention |
|---|---|---|
| obs | 45 | body angular velocity 3, unit projected gravity 3, absolute q 12, dq 12, command 3, previous normalized action 12 |
| state | 12 | position, velocity, local rotation vector, angular velocity as four triples |
| jac | 4 × 3 × 3 | leg geometric Jacobian, dq to foot velocity |
| arms | 4 × 3 | center of mass to each foot, meters |
| qnom | 4 × 3 | nominal absolute joint angles in radians |
| cmd | 3 | forward, lateral and yaw commands, in the same tracking frame as state |
| labels | 4 × 3 | contact, load and slip. See force_labels in events.py |

Use FL, FR, RL, RR, three joints per leg. Reorder simulator DOFs explicitly. Express state, arms, inertia and Jacobians in one gravity-aligned frame over each local segment. The diagonal inertia is a local approximation. Match the environment action map to qnom + 0.25 u, gains 20 and 0.5, dt 0.01 s. Force labels assume positive normal reaction in N, tangential speed in m/s and robot weight in N (scalar or N×1). Never supply future observations to the actor.

Run `python scripts/bridge.py --factory your_task:make --mode forecast --out outputs/run` in the simulator environment. The module name belongs to the installed task. Config files contain the reference interface settings. The network in control.py has fixed widths, gains and tick rate. Match these before changing a config. The included manager bridge has been exercised on the API fixture only. It does not install or construct an Isaac scene.

The bridge uses a detached history, 24 aligned steps and 4 clipped epochs. Terminal and time-limit resets stop bootstrapping, mask future labels and initialize the next history by repeating the reset observation. The trace includes a done flag. For auto-resetting environments exclude done rows from motion metrics because they may contain reset values. Record terminal observations separately for physical outcomes. Seed, measure and save the simulator setup independently of the tensor fixture.
