# Scope of the release

| Evidence | What it establishes |
|---|---|
| [Timing study](REPRODUCIBILITY.md) | Paired GRU training, closed-loop planar tracking, latency and transition interventions |
| [Local model](method_equations.md) | Derivative check under three known support masks |
| [Task bridge](ISAAC_LAB_INTEGRATION.md) | 12-joint tensor contracts, short-horizon learning, checkpoint and evaluation paths tested with a CPU fixture |
| [Field protocol](experiment_protocol.md) | Outcome definitions and annotation importer |

No whole-body or field performance is inferred from the planar model. The original smoke runner and its checkpoint format are independent legacy diagnostics.
