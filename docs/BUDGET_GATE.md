# Budget gate with batched full-source direct fallback

This stage implements the practical fix identified in the [development/validation diagnosis](ADAPTIVE_GAP_DIAGNOSIS.md). It uses only the four development and eight validation physical tasks. It does not change the old algorithms, frozen selection or test artifacts, and it does not run test cases.

## Rule and implementation

The policy copies the **already frozen overall fixed choice and adaptive choice** at each of the original thirty caps. It does not select a new policy from field errors. If the overall fixed choice is a balanced full-source direct solve and its complete setup plus the declared horizon of fits plus gate overhead fits both caps, choose it. Otherwise admit the existing adaptive choice only if its setup and initial checkpoint are certified after gate overhead. Otherwise explicitly report no certified route. An unavailable route is not replaced silently by an unselected method.

The gate accepts only public metadata: a cap, the committed policy IDs, and conservative setup/fit certificates copied from the frozen validation **cost columns**. Certificates take the maximum over the eight validation tasks and apply only to the declared mesh, source dimensions and sensor-count range. The numerical runner validates that scope and checks the prepared certificates again. No observation, source residual, physical truth, pooled field or reconstruction error enters `decide`.

The coordinator sends an eight-byte `!BBHI` command to each of two sites once per horizon: version, route, rank and policy ordinal. This costs **16 additional setup bytes**, including for a communicated unavailable decision. No local diagnostic is computed, so gate local products are zero. Coordinator comparisons and arithmetic remain excluded under the original cost model; the rule does not introduce an uncharged local probe.

The chosen public direct route prepares only its public basis and the symmetric stiffness needed for full flux correction. Its context has no adaptive family, retained source space or full joint KKT setup. The coefficient-informed direct route additionally prepares and pays for its chosen coefficient basis. Benchmark controls prepare their own old contexts separately; those preparations are not inputs to the gate.

For each site and each fit, `batched_local` computes

$$A_i=L_iL_i^T,\qquad X_i=A_i^{-1}[B_i\operatorname{diag}(V_r,V_r),d_i].$$

It makes **one full-source Cholesky factorization and one multi-right-hand-side solve** per site. It then sends one final condensed summary, recovers all source coefficients, and uses the existing full weak-flux correction. There is no projection onto a small retained source basis. The local factors are charged per fit; they are not reused across noise realizations. No iterative interface widening is added in this stage. This batches the same established algebra already used by the strong fixed Cholesky baseline; no speedup or novelty relative to that baseline is claimed.

All original charges remain: coefficient/public setup where needed, source factorization, projections, multi-RHS substitution, condensation, recovery, summary/reply bytes and full flux correction. Common FEM/physical-map preparation, reference calculation, evaluation metrics and coordinator arithmetic remain excluded, exactly as before. Benchmark wall time is not deployment runtime.

## Reproduction

From the GitHub folder, install `requirements-poisson-2d.txt`, then:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/budget_gate.py --config configs/budget_gate.json --phase run --output-dir runs/budget_gate
python -m unittest discover -s scripts -p "test_*.py"
```

Use the committed `configs/budget_gate_policy.json` for reproduction. `--phase freeze` deterministically rebuilds it from the unchanged frozen selection and validation cost records; that is a separate definition step, not a requirement before each run. Commit definitions and policy before the reported run. All thirty original caps are evaluated on all sixty noisy development/validation datasets. Methods without a certified choice remain explicit. Five noise repeats are summarized by task medians, then means across four development or eight validation tasks; the validation stage is reused development evidence, not a new unbiased generalization result.

Outputs include every fit, task medians, paired comparisons against the six frozen comparator groups, route/certificate decisions and a manifest with processed task IDs, input/code/output hashes, environment and revision. Primary comparisons remain the two five-fit caps used in the preceding diagnostic. Results and a verification command will be added after execution.
