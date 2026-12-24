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
python scripts/verify_budget_gate.py --output-dir runs/budget_gate
python -m unittest discover -s scripts -p "test_*.py"
```

Use the committed `configs/budget_gate_policy.json` for reproduction. `--phase freeze` deterministically rebuilds it from the unchanged frozen selection and validation cost records; that is a separate definition step, not a requirement before each run. Commit definitions and policy before the reported run. All thirty original caps are evaluated on all sixty noisy development/validation datasets. Methods without a certified choice remain explicit. Five noise repeats are summarized by task medians, then means across four development or eight validation tasks; the validation stage is reused development evidence, not a new unbiased generalization result.

Outputs include every fit, task medians, paired comparisons against the six frozen comparator groups, route/certificate decisions and a manifest with processed task IDs, input/code/output hashes, environment and revision. Primary comparisons remain the two five-fit caps used in the preceding diagnostic. The verifier reconstructs the policy from the frozen cost columns, checks split coverage and every cap, recomputes summaries/comparisons, reproduces the frozen validation risks, and compares every direct fallback with the same fixed fit. It checks the shared split-guard helper against its bytes at the recorded definition commit, so use a normal Git clone with history.

## Results

Definitions, tests and the policy were committed as `cd73b81` before the clean reported run. The run took **41.23 seconds** with Python 3.14.0, NumPy 2.3.4, SciPy 1.17.1 and one OpenBLAS thread on Windows. A second run reproduces all four numerical CSVs byte for byte. The verification report also reproduces; manifests differ intentionally in timing and worktree state. All **67 tests pass**, including four new gate/batching/regional-source/reference tests. The first run's clean manifest is the archived one.

Errors below are means of task-level five-noise median relative physical field errors. Costs include setup and all five fits. The cap in each label is per fit; the total allowed primary cost is 150,000 bytes/30 million products, and the larger total allowance is 320,000 bytes/120 million products.

| Cases / cap per fit | Gated error | Old adaptive error | Frozen fixed-direct error | Gated total bytes | Gated total products |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development / 30k bytes, 6m products | 1.1873% | 11.3713% | 1.1873% | 46,616 | 27,777,772 |
| Validation / 30k bytes, 6m products | 2.3886% | 15.1397% | 2.3886% | 46,616 | 27,777,772 |
| Development / 64k bytes, 24m products | 1.1641% | 7.3649% | 1.1641% | 66,136 | 33,642,892 |
| Validation / 64k bytes, 24m products | 2.3734% | 11.7316% | 2.3734% | 66,136 | 33,642,892 |

At the primary validation cap, old adaptive costs 104,720 bytes/28.604 million products and fixed direct costs 46,600 bytes/27.778 million. At the larger validation cap, old adaptive costs a mean 278,177 bytes/90.106 million products and fixed direct costs 66,120 bytes/33.643 million. The gate therefore closes the source-space accuracy regression at these caps by choosing the existing strong solve, with **16 additional bytes over fixed** and identical modeled local work. It is better than old adaptive on every one of the four development and eight validation task medians at both caps, and ties fixed direct on all of them.

### All thirty caps, including the limits

| Gate route | Caps | Successful noisy fits | Result |
| --- | ---: | ---: | --- |
| Batched full-source direct | 14 | 840 | All recorded metrics equal the frozen overall fixed comparator; same local work and online traffic, plus 16 gate setup bytes |
| Existing adaptive | 5 | 300 | Deducted gate bytes do not change the resulting fits in this cohort; no direct candidate from the frozen overall choice is available |
| No certified route | 11 | 0 | 660 records explicitly retain unavailability and the communicated gate decision; no numerical solve is attempted |

Gate execution is eligible at nineteen caps versus fifteen for the old adaptive and twenty-one for fixed overall. At two caps—one fit/30,000 bytes/1.8m products and five fits/9,384 bytes/1.8m products—the frozen fixed PCG method is eligible but neither gated route is. These are **limits of this gate**, not proof that no solver can fit the budgets. No new rank or solver is selected to hide that coverage gap.

On the fifteen mutually eligible old-adaptive caps, both development and validation mean errors improve at ten caps and tie at five. On the nineteen mutually eligible fixed-overall caps, validation mean errors tie at fourteen and are worse at five. Those five low-work caps keep the old adaptive route. Development means at these five improve at two caps and worsen at three; this does not override the validation result. Full six-comparator tables, including classical, joint, retained and incremental controls, remain in the outputs.

There are 12,600 fit records across the gate and six comparator groups: **7,260 successful fits** and 5,340 explicitly unavailable records. These are reused analyses of sixty noisy datasets from twelve independent physical tasks, not thousands of new physical cases. Every successful fit satisfies its setup-inclusive cap and flux tolerance. Maximum full flux residual is $4.40\times10^{-16}$ for the gate and $3.27\times10^{-15}$ across all successful controls. The direct path uses two full-source factorizations and two batched solves per fit, with 25 RHS columns per site at rank twelve and 33 at rank sixteen. Unit tests independently check full-interface direct agreement with pooled below $10^{-9}$ and coefficient-informed/public-route agreement with the old solver.

## Interpretation and next gate

The proposed low-work extension is now completed in the [balanced PCG/joint gate](BALANCED_BUDGET_GATE.md). It covers the same twenty-one caps as fixed overall, including the two PCG-only caps, and reproduces all fixed results plus sixteen setup bytes. Its low-work validation errors remain about 23–30%; routing equivalence does not establish high accuracy or an adaptive advantage. The direct-only results and their original reproduction files remain historical, unchanged artifacts.

The requested practical regression fix works wherever the direct route is admitted. It **matches an existing fixed method**, spends sixteen extra bytes, and does not establish a new adaptive contribution. The gate uses the previous validation-selected choices and is evaluated on the same validation tasks; this is implementation/development evidence, not a new held-out finding. Test cases and test result files were neither run nor used, and their bytes remain unchanged.

The remaining practical issue is the lowest-work regime and the two uncovered PCG caps. A separate next change could admit the already validated balanced fixed PCG/joint route as an additional fallback before experimenting with new enrichment. That would be a broader solver selector and must charge its own route setup, rather than silently borrowing the direct branch's certificate. Separately, any claimed allocation improvement needs a useful gain over these strong fixed routes, a separately frozen policy and a fresh held-out cohort. This stage adds no neural training or external dataset.

## Checked artifacts

| Artifact | Contents |
| --- | --- |
| [Configuration](../configs/budget_gate.json) and [frozen policy](../configs/budget_gate_policy.json) | Original caps, copied policy IDs, conservative cost certificates, applicability and input hashes |
| [Fit records](../examples/budget_gate_fits.csv) | All 12,600 successful/unavailable method/cap/noise records and direct factor/batch counts |
| [Task summaries](../examples/budget_gate_tasks.csv) | Five-noise medians and total setup-inclusive costs |
| [Comparisons](../examples/budget_gate_comparisons.csv) | All six comparator groups on development and validation, with coverage and paired task wins/ties/losses |
| [Gate decisions](../examples/budget_gate_decisions.csv) | Routes, reasons, overhead and quoted setup/online bounds for every task/cap |
| [Manifest](../examples/budget_gate_manifest.json) and [verification](../examples/budget_gate_verification.json) | Clean definition revision, exact processed IDs, code/input/output provenance and cost/conservation/replay audit |

For a second reproduction, use `--output-dir runs/budget_gate_replay`, run its verifier, and compare the four `budget_gate_*.csv` files plus `budget_gate_verification.json` with the checked copies. The original algorithm files and frozen task/selection definitions remain intact; the new module deliberately lives outside their fingerprint glob so the previous experiment remains reproducible.
