# Affordable terminal expansion in the joint solver

This experiment changes one stopping decision in the joint source/interface solver. The [action diagnostic](JOINT_ACTION_DIAGNOSTIC.md) found 60 premature stops with helpful affordable direction expansions. The new rule takes the next expansion when no next local-iteration level is affordable. It does not change local progression, response generation, basis families, observations, setup, cost formulas or fixed controls.

## Experiment defined before evaluation

The [new configuration](../configs/poisson_2d_hard_joint_terminal.json) has the same 30 cap combinations, one/five-fit setup horizons and five noise seeds as [the previous configuration](../configs/poisson_2d_hard_adaptive.json). Its only additional setting is `terminal_expansion: true`. The legacy setting remains available to reproduce the original controls and diagnostic.

When a direction expansion is the only affordable action, the joint controller performs it without a probe. A probe comparing local work with expansion is unnecessary when the local action cannot fit. Actual command, factor upload, reply and local computation are still paid at every checkpoint. If both actions are available, the earlier local-first choice is retained. If neither fits, stop. Decisions and cost checks use only the declared local state and budget, never pooled or physical reference answers.

At a fixed local iteration level, the old PCG columns are retained when new directions are added. Before numerical rank truncation, their raw source span is nested, so an exact constrained refit cannot worsen the inverse objective. The relative SVD cutoff can affect that nesting numerically; this experiment checks objective behavior and field error explicitly. Neither this algebra nor the previous diagnostic guarantees improved physical field accuracy on unseen tasks. We do not add old response directions across local-iteration changes in this experiment.

## Reproduce locally

Run from the repository root in the [pinned CPU environment](../requirements-poisson-2d.txt):

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_joint.py --config configs/poisson_2d_hard.json --budgets configs/poisson_2d_hard_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_hard_joint_terminal.json --output-dir runs/joint_terminal
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux/macOS set `export OPENBLAS_NUM_THREADS=1`. This recomputes the earlier fixed/adaptive Jacobi and PCG controls, trace corrections, direct Cholesky controls and fixed joint PCG sweep from the same settings. Outputs use prefix `poisson_2d_hard_joint_terminal_pcg_` with `fits`, `fixed`, `summary`, `decisions` CSVs and a manifest. The manifest records code revision, clean state, input/output hashes, dependency versions and diagnostic wall time. Setup and all paid checkpoints remain inside the original modeled byte/work caps; coordinator arithmetic, common finite-element preparation and network framing retain the prior exclusions.

To reproduce the previous joint controller, use `--adaptive configs/poisson_2d_hard_adaptive.json` and a separate output directory. Its original CSV filenames and rows remain unchanged. The fixed choices are still selected retrospectively on this development task. This experiment is not held-out validation or a real-data application.
