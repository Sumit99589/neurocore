# NeuroCore milestones

The CPU workflow is the release gate. Each stage adds offline tests. See reports for measured evidence and remaining experiments.

1. Lock dependencies, build the Python package, verify pytest and Ruff.
2. Learn byte merges after document splitting. Cache packed streams with provenance.
3. Validate a reference decoder, including its causal mask and gradients.
4. Train with AdamW and validate deterministic checkpoint continuation.
5. Score shifted targets and sample incrementally with reproducible generators.
6. Check SDPA, rotary and grouped heads against small oracles.
7. Run bounded benchmarks and controlled ablations, archive raw logs.
8. Serve validated inspection and generation requests, integrate Studio.
9. Reproduce from a clean installation, document scope, distribute source and evidence.

Future research depends on independent replications, larger fixed budgets and device-specific validation. Full training and paid infrastructure require separate approval.
