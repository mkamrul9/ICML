# Affordable terminal expansion in the joint solver

The subsequent [retained-direction experiment](JOINT_RETAINED_DIRECTIONS.md) preserves earlier local source spaces and separately charges their larger computation and messages. The original terminal-expansion configuration below remains available as its control.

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
python scripts/verify_joint_terminal.py --output-dir runs/joint_terminal
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux/macOS set `export OPENBLAS_NUM_THREADS=1`. This recomputes the earlier fixed/adaptive Jacobi and PCG controls, trace corrections, direct Cholesky controls and fixed joint PCG sweep from the same settings. Outputs use prefix `poisson_2d_hard_joint_terminal_pcg_` with `fits`, `fixed`, `summary`, `decisions` CSVs and a manifest. The manifest records code revision, clean state, input/output hashes, dependency versions and diagnostic wall time. Setup and all paid checkpoints remain inside the original modeled byte/work caps; coordinator arithmetic, common finite-element preparation and network framing retain the prior exclusions.

To reproduce the previous joint controller, use `--adaptive configs/poisson_2d_hard_adaptive.json` and a separate output directory. Its original CSV filenames and rows remain unchanged. The fixed choices are still selected retrospectively on this development task. This experiment is not held-out validation or a real-data application.

## Results at the original caps

The benchmark definition was committed as `6fff699` before the full evaluation. The checked run used Windows, Python 3.14.0, NumPy 2.3.4 and SciPy 1.17.1 with one OpenBLAS thread. A complete rerun of all controls and the new fits took about 40 seconds on this machine; this is experiment runtime, not a simulated network performance measurement.

All 105 feasible fits remain feasible: 60 improve field error relative to the previous joint controller and 45 are unchanged. Across 21 feasible family/cap comparisons, median field error improves in 12, ties in nine and worsens in none. All final stops now occur because no next action fits or the configured action levels are exhausted. The new rule takes 95 terminal expansions across the five noise realizations and repeated caps.

For five fits with a 320,000-byte total allowance and 24 million modeled local products per fit before setup, results are:

| Method | Total bytes, including setup | Total modeled local products | Median field error to pooled | Median field error to physical reference |
| --- | ---: | ---: | ---: | ---: |
| Previous adaptive public joint PCG | 152,560 | 52.63 million | 4.3518% | 4.5763% |
| Terminal-expansion adaptive public joint PCG | 272,160 | 85.87 million | 2.9937% | 3.2625% |
| Fixed joint PCG | 116,540 | 90.39 million | 2.8940% | 3.2369% |
| Fixed full Cholesky with full balance | 258,960 | 73.98 million | $3.44\times10^{-11}$% | 1.2395% |

The improvement uses more of the available allowance; it is not a reduction in total consumed cost relative to the previous controller. With a single fit capped at 64,000 bytes and six million local products, public adaptive error improves from 15.2827% to 15.0703%. At the earlier representative five-fit 150,000-byte/six-million-product cap, it remains 4.7217% because no additional expansion fits. The [complete comparison CSV](../examples/poisson_2d_hard_joint_terminal_pcg_comparison.csv) includes all 21 feasible family/cap cases.

Against fixed joint PCG the revised controller still ties four comparisons and trails 17. It trails the strongest earlier fully balanced fixed control in all 21. This corrects premature stopping, but does not establish an adaptive advantage, generalization or publication novelty.

## Expansion-level checks and limits

Replaying each terminal expansion shows that 85 of the 95 improve both measured field errors. Ten individual expansions worsen both errors even though the constrained inverse objective decreases. Each of those fits still ends better than the previous controller. The largest field-to-pooled increase from a single expansion is about 0.0674 percentage points. This demonstrates the difference between fitting the regularized observation objective and matching an evaluation reference. The rule cannot know reference error during deployment and should not be described as selecting only beneficial physical-error updates.

Every terminal expansion preserves the earlier numerical source space to a maximum Frobenius containment defect of $3.64\times10^{-15}$, and none increases the objective beyond the checked tolerance. Full flux, trace stationarity and projected source stationarity pass throughout their replay. Across final fits, the largest full flux residual is $6.96\times10^{-16}$, trace stationarity is $2.09\times10^{-16}$, and projected source stationarity is $2.04\times10^{-17}$.

The verification script checks every one of the 470 decision records against the original caps after deducting setup. It replays terminal trajectories, checks encoded checkpoint costs, confirms that each fallback had no affordable next local level, and checks objective/nesting/conservation. It also verifies all 390 unchanged control summary rows and the 110 fixed joint candidates. All 44 repository tests pass, including regressions for both formerly blocked stop reasons. The legacy diagnostic still exactly reproduces its original 105 fits and 375 decisions. A second full run reproduces all six numerical CSVs, including the derived comparison and expansion audit, byte for byte.

| Checked artifact | Contents |
| --- | --- |
| [Fits](../examples/poisson_2d_hard_joint_terminal_pcg_fits.csv) | Final source widths, work, bytes, errors, objective and KKT checks |
| [Fixed sweep](../examples/poisson_2d_hard_joint_terminal_pcg_fixed.csv) | The unchanged 110 fixed joint candidates |
| [Summary](../examples/poisson_2d_hard_joint_terminal_pcg_summary.csv) | All 450 matched-cap control/adaptive rows |
| [Decisions](../examples/poisson_2d_hard_joint_terminal_pcg_decisions.csv) | All 470 decisions, including 95 probe-free terminal expansions |
| [Comparison](../examples/poisson_2d_hard_joint_terminal_pcg_comparison.csv) | Old/new metrics and eligible fixed controls |
| [Expansion replay](../examples/poisson_2d_hard_joint_terminal_pcg_expansions.csv) | Before/after errors, objective, nesting, flux and charged work for every terminal expansion |
| [Manifest](../examples/poisson_2d_hard_joint_terminal_pcg_manifest.json) and [verification](../examples/poisson_2d_hard_joint_terminal_pcg_verification.json) | Provenance, checksums and audit counts |

The observations are still generated data for one physical task with five noise repetitions. See [the data protocol](DATA_PROTOCOL.md). The next separate issue is nonnested source spaces across local-iteration changes, identified in the earlier diagnostic; addressing it would require new setup/packet accounting and a separate experiment. Independent physical-task validation remains necessary before making a positive allocation claim.
