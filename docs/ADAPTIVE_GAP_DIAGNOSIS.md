# Adaptive gap diagnosis: development and validation only

This is an exploratory diagnosis of the frozen method, not a new performance evaluation. The runner filters the committed task definitions to four development and eight validation physical cases **before** preparing a numerical context. It rejects test roles. It does not load test result files, change any frozen choice, or change a production `poisson_2d*.py` algorithm.

## Diagnostic plan

Replay the validation-selected adaptive, overall fixed, retained and incremental methods at the primary five-fit cap (30,000 bytes and six million modeled products per fit) and the larger five-fit cap (64,000 bytes and 24 million products per fit). Charge each frozen method's original setup and online costs. Use five noisy repeats per task, plus one separate noise-free intervention with the same material, sources and sensor locations. The noise-free task is not five independent observations.

Inspect the retained source widths, local response residuals and conditioning, full versus projected source stationarity, controller paths, and paid traffic/work. Fork the next local and port actions from each visited checkpoint to compare actual objective and field changes with the logged proxies. These forks are diagnostic computations; only those marked affordable would fit the remaining modeled budget, including the comparison probe used by the original decision.

For causal source-space interventions, refit the same full-flux constrained objective after replacing the source basis by exact response columns, appending those columns to the retained basis, or appending one current coupled-source residual correction per region. Compare diagonal-PCG corrections at 1, 4 and 16 iterations with an exact local inverse correction. A complete-source joint refit is the pooled-solver reference. All these interventions are explicitly **unbudgeted**, use additional computation, and cannot be presented as equal-budget competitors.

To separate representation from fitting, calculate an oracle lower bound on field error in the *existing* source spaces. With $c_i=W_i a_i$, full flux implies

$$t=-G^{-1}[F_1W_1\;F_2W_2]a,\qquad G=G_1+G_2.$$

Substitute this trace into $u_i=U_iW_i a_i+H_it$ to form a global feasible-field map $T_W$. Least-squares fits to the complete physical reference and, separately, the pooled field give $\min_a\|T_Wa-u_*\|/\|u_*\|$. These are diagnostic capacity bounds using unavailable full-field information, not implementable online methods. A high bound means that changing the fitting rule while keeping $W_i$ cannot close the field gap.

## Reproduction

Run from the GitHub folder with the pinned dependencies:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/diagnose_adaptive_gap.py --config configs/adaptive_gap_diagnostic.json --output-dir runs/adaptive_gap
python -m unittest discover -s scripts -p "test_*.py"
```

The configuration fixes the splits, two caps and residual-correction iteration levels. Output includes per-fit interventions, per-site conditioning/response diagnostics, checkpoint paths, local/port counterfactuals, source-space capacity floors, task-median summaries and a manifest of processed task IDs, input/code/output hashes, revision and environment. The manifest records any worktree changes truthfully. Numerical CSVs should replay byte for byte in the recorded environment; timing and manifests need not.

The diagnostic module deliberately sits outside the frozen `poisson_2d*.py` fingerprint set. It verifies those production hashes remain unchanged during execution. Three regression tests check split exclusion, the flux-feasible field map against independently evaluated regional fields, and complete-source agreement with pooled/full KKT stationarity. Results and the evidence-based next fix will be recorded after the full development/validation run.
