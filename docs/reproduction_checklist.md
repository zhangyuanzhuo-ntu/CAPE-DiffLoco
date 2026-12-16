# Run checks

1. Use a clean environment and record the package versions.
2. Run pytest and the fixture commands in README.md.
3. Regenerate the benchmark, warnings, gradient probe and plots in that order.
4. Compare seed_summary.csv to the archived values, allowing for floating-point and runtime differences.
5. Keep primary trials and derived aggregates in separate directories. See [evaluation design](experiment_protocol.md).
