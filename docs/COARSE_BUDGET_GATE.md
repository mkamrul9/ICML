# Explicit 96-coefficient, twelve-interface-mode gate route

This implements the source-model route identified in the [low-work diagnosis](LOW_WORK_DIAGNOSIS.md). The new gate is version three and has its own configuration/policy/source. Existing solvers, gate versions, frozen selections and earlier artifacts remain reproducible and unchanged. Only the four development and eight validation tasks are evaluated; held-out cases are excluded before numerical preparation.

## Model and routing contract

The new route retains x-source modes 0–7 and y-source modes 1–12, **96 coefficients per region**, from the original 192-coordinate source space. It solves that restricted inverse by a batched Cholesky calculation with **twelve public sine interface modes**, then applies the complete weak-flux correction. Omitted source coefficients are explicitly zero in the full 192-coordinate output. This is an approximation/model choice, not an exact solve of the original full-source inverse.

The gate keeps the frozen full-source direct choice where its complete certificate fits. Otherwise it tries the explicit coarse-source route before the older PCG/joint/adaptive options, each with its own certificate. A cap with no certified route remains explicit. Decisions use only the committed catalog and cost metadata, never truth, pooled fits, error measurements or a source-selection oracle. The supported source-mode ordering, mesh, source count and sensor range are checked.

Each site receives an eight-byte `!BBHI` command once per horizon: version three, route code, port rank and catalog ordinal. The ordinal identifies the pre-agreed source cutoff. Two sites cost **sixteen setup bytes** and no local diagnostic products, as in earlier gates. The chosen coarse route prepares only its public basis/stiffness and restricted matrices: no coefficient SVD, adaptive family, full-source Cholesky or joint setup is executed on this path.

Each fit makes one **96-by-96** local factorization and one solve with 25 right-hand sides per region. All source-factor, projection, substitution, condensation, recovery, summary/reply and full-flux costs use the actual reduced dimension. Public stiffness setup and the model-choice command remain paid. Common FEM/maps/local-system formation, reference evaluation, coordinator arithmetic and memory gather/embedding remain excluded under the original model. Local factors are paid per fit, with no reuse across noise repetitions. This is not an end-to-end runtime model.

## Comparators and correctness

Evaluate all thirty original caps on the sixty existing development/validation noisy datasets. Controls include the previous balanced gate, a **fixed identical 96-coefficient/twelve-mode solve without the gate's sixteen-byte charge**, and the six original frozen comparator groups. The old fixed registry did not include source truncation; report gains over those methods separately from the identical fixed coarse control.

Also rerun the nine predefined fixed coarse source/port candidates as task-level controls. These do not change the predeclared gate choice or search for a per-task winner. The 96/twelve-mode choice was identified using prior development/validation evidence; current validation is reused implementation evidence, not a new unbiased generalization result.

For each dataset, independently fit the **restricted** global response matrix to the original measurements and compare a complete-interface restricted regional solve against it. This checks correctness of restriction, coefficient embedding and full flux. Original-source truth and original pooled metrics remain the accuracy endpoints in the main comparisons; agreement with the restricted pooled model must not be called original-model pooled equivalence. References and candidate-grid runs are offline benchmark work, not inputs to the execution gate.

## Reproduction

From the GitHub folder with pinned dependencies:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/coarse_budget_gate.py --config configs/coarse_budget_gate.json --phase run --output-dir runs/coarse_budget_gate
python -m unittest discover -s scripts -p "test_*.py"
```

Use the committed `configs/coarse_budget_gate_policy.json`; `--phase freeze` deterministically reconstructs it from frozen original IDs/costs and the explicit model configuration, leaving prior policies unchanged. Definitions are committed before the reported run. Outputs contain all fits, task medians, eight paired comparator groups, gate certificates, fixed-grid fits/summaries, restricted pooled references and a manifest with code/support/input/output hashes, processed task IDs and environment. Results and an auditor follow after execution.
