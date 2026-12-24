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
python scripts/verify_adaptive_gap.py --output-dir runs/adaptive_gap
python -m unittest discover -s scripts -p "test_*.py"
```

The configuration fixes the splits, two caps and residual-correction iteration levels. Output includes per-fit interventions, per-site conditioning/response diagnostics, checkpoint paths, local/port counterfactuals, source-space capacity floors, task-median summaries and a manifest of processed task IDs, input/code/output hashes, revision and environment. The manifest records any worktree changes truthfully. Numerical CSVs should replay byte for byte in the recorded environment; timing and manifests need not.

The diagnostic module deliberately sits outside the frozen `poisson_2d*.py` fingerprint set. It verifies those production hashes remain unchanged during execution. Three regression tests check split exclusion, the flux-feasible field map against independently evaluated regional fields, and complete-source agreement with pooled/full KKT stationarity. The verifier checks all input/output/code hashes, exact task coverage, frozen validation-risk reproduction, setup-inclusive costs, full-flux tolerances, nested-objective progress, capacity bounds and complete-source agreement with pooled. It never opens a held-out result file.

## Results

The definitions were committed at `86bfbf4` before the full diagnostic. The clean-tree run took 43.73 seconds in the manifest environment: Windows, Python 3.14.0, NumPy 2.3.4, SciPy 1.17.1, one OpenBLAS thread. It used the existing **60 noisy development/validation datasets** and twelve noise-free interventions, each at two caps. There are 1,584 intervention records, 288 regional diagnostics, 1,062 action forks, 675 path records and 144 capacity checks. These are repeated analyses of twelve physical tasks, not 1,584 independent cases. Frozen validation risks reproduce within $10^{-11}$.

Errors below are means over physical tasks of within-task noise medians. Noise-free values use one fit per task. All errors are relative to the fine physical reference; percentages are not errors to pooled.

| Cases / five-fit cap | Adaptive | Frozen fixed direct | Oracle floor inside adaptive source space | Adaptive, noise-free |
| --- | ---: | ---: | ---: | ---: |
| Development / 30k bytes, 6m products per fit | 11.3713% | 1.1873% | 10.0055% | 11.3320% |
| Validation / 30k bytes, 6m products per fit | 15.1397% | 2.3886% | 13.7818% | 15.0115% |
| Development / 64k bytes, 24m products per fit | 7.3649% | 1.1641% | 5.4365% | 7.3098% |
| Validation / 64k bytes, 24m products per fit | 11.7316% | 2.3734% | 8.5985% | 11.5926% |

### Main cause: the available source directions cannot represent an accurate field

Every primary noisy fit finishes at rank one, PCG target 16, with **nine retained source directions per region**. Each region has 192 source coefficients. The full 39-node trace and its 39 multipliers are still solved at the coordinator; rank one does **not** mean only one interface value is solved. It means that local source-response columns are generated from only one port direction, plus the source-load response, at the accepted iteration levels.

The oracle physical-error floor is already worse than the frozen fixed result on **all 60 noisy development/validation fits at each cap**. At the primary validation cap it is 13.78%, close to the actual 15.14%. Even perfect observations and perfect optimization *inside these existing spaces* cannot reach the fixed solver's 2.39%. At the larger cap, 49 fits stop at rank one/64 iterations, five at rank three/16 and six at rank five/16; the source spaces contain twelve or seventeen directions. Their capacity floors remain too high.

The fixed Cholesky control solves the full local $192\times192$ source inverse for its reduced interface right-hand sides; it does not first replace that inverse by $W_i(W_i^TA_iW_i)^{-1}W_i^T$. At the primary cap it uses twelve sine port directions, versus the adaptive response generator's one. These are different source-response spaces and different local inverse accuracies. Merely comparing the two interface rank labels hides this distinction.

### Inaccurate local responses and misleading proxies are additional problems

Across noisy primary regional fits, $\kappa_2(A_i)$ ranges from $2.53\times10^4$ to $7.44\times10^6$. The median Frobenius relative response residual $\|R_i-A_iX_i\|_F/\|R_i\|_F$ is **0.371**, and median error to the exact response is **0.798**. Sixteen diagonal-PCG iterations are not close to an accurate local inverse in these cases.

The current local score uses $D_i^{-1}r_i$, $D_i=\operatorname{diag}(A_i)$, instead of the true inverse correction $A_i^{-1}r_i$. Comparing the resulting **unconstrained regional field corrections**, the median norm ratio is 0.0293 and median directional cosine is only 0.0810; some cosines are negative. This is evidence that the proxy is a poor approximation to that local inverse correction. It is not by itself a measurement of global coupled objective gain or a proof that every local/port ranking is wrong.

Full flux balance and projected stationarity are correct: maximum projected source residual for adaptive fits is $2.36\times10^{-17}$, while the unprojected source-residual norm remains between $1.67\times10^{-5}$ and $5.72\times10^{-4}$. Solving the small constrained problem exactly does not solve the full source inverse. The complete-source joint reference agrees with pooled within $3.78\times10^{-12}$. Maximum flux residual over **all** diagnostic interventions, including poorly conditioned exact replacement fits, is $1.31\times10^{-13}$. Numerical conservation does not certify a physically accurate inverse reconstruction.

### Controller overhead matters, but a threshold change is insufficient

At the primary cap, adaptive ties the fixed retained and incremental source-space schedules on all sixty noisy fits. It pays more to reach the same endpoint. Across validation tasks, its mean total five-fit costs are **104,720 bytes and 28.604 million products**, versus **46,600 bytes and 27.778 million products** for rank-12 fixed Cholesky. The fixed method is both more accurate and cheaper in the declared cost model. The allowance is 150,000 bytes and 30 million products over five fits.

At the larger validation cap, adaptive uses a mean 278,177 bytes and 90.106 million products, versus 66,120 bytes and 33.643 million for rank-16 fixed Cholesky. Its slightly better error than the retained control at this cap does not close the gap to the strong comparator.

None of the stopped paths has an affordable next declared action under the conservative action bounds. At the primary cap, all 120 noisy checkpoint comparisons with both actions affordable choose the better immediate field action. At the larger cap, 26 of 180 choose the worse immediate field action. These repeated checkpoint counts are exploratory, not independent statistical trials. The primary failure therefore cannot be attributed to the earlier premature-stopping bug or to systematically choosing the worse *immediate* affordable action. This does not rule out better multistep plans, smaller iteration increments or different action classes.

### Offline interventions: neither one extra correction nor exact narrow columns solves the problem

| Unbudgeted diagnostic refit | Development, primary | Validation, primary | Validation, larger cap |
| --- | ---: | ---: | ---: |
| Frozen adaptive (budgeted reference) | 11.3713% | 15.1397% | 11.7316% |
| Replace retained space by exact current response columns | 8.4905% | 14.9084% | 13.0349% |
| Append exact current response columns, preserving old directions | 5.6354% | 11.2602% | 10.1995% |
| Append current coupled residual, one exact inverse direction per site | 11.5921% | 14.1954% | 10.6056% |
| Append one residual direction from 16 PCG iterations per site | 10.1379% | 13.5033% | 10.3466% |
| Complete-source joint reference | 1.1641% | 2.3742% | 2.3742% |
| Frozen fixed direct (budgeted comparator) | 1.1873% | 2.3886% | 2.3734% |

The residual here is the **current coupled** $r_i=A_ic_i+B_iz-d_i$, rather than a residual of an isolated response column. Each appended fit preserves the old source space, refits sources and trace together, and lowers the fitted objective. It need not lower physical error: the exact residual intervention worsens the development mean at the primary cap. Exact response replacement also discards old directions and can be worse than adaptive. The saved files include 1- and 4-iteration corrections as well. These experiments distinguish inverse-solve accuracy, source-space coverage and physical error; none is an eligible equal-budget replacement.

## Next fix: add a full-source direct path before paying adaptive setup

The next implementation should make the solver/action family aware of the cost of an accurate local inverse. **First add a batched, full-source Cholesky route with an up-front budget gate and the already validation-selected balanced fixed solve as the fallback.** At the current dimension, the existing route already proves that a much better answer fits the cap at lower modeled cost. Avoid spending the available work constructing and coordinating a source space whose demonstrated capacity is inadequate.

Concretely:

1. Before adaptive setup, price the existing complete local inverse route, port count, flux correction, setup and final messages. Keep the current rank-12 primary/rank-16 larger-cap fixed policies as the reference branch; selecting these is existing validation evidence, not a new test-derived choice. A gate must account for *all* costs of its own diagnostics before committing to either branch.
2. Factor $A_i=L_iL_i^T$ once per fit on that route. Recover $X_i=L_i^{-T}L_i^{-1}[B_i\operatorname{diag}(V_r,V_r),d_i]$ in the full source coordinates. Batch available port work and cache this factor if the interface is widened within the fit. Do not silently amortize a new factor across fits or exclude it from setup. This uses established linear algebra and is not itself a novelty claim.
3. Preserve full weak flux balance with the existing balanced fixed route initially. Any later joint source/interface extension must pay its own setup and preserve that constraint. Compare direct fallback, batched direct work, the existing adaptive method and single-upload controls at the unchanged caps. A fallback that simply reproduces fixed is a valid regression fix, **not evidence that adaptation is superior**.
4. Only then test residual-driven enrichment or a better gain estimate as a distinct development experiment. Use *current coupled* residuals and action-size/cost control; the one-direction results here show potential but do not justify adopting them as the solution. If iterative local work is the research target, scale the problem until the direct crossover is measured, while retaining the direct comparator.

The implementation gate is to reproduce the fixed branch numerically and within its charged costs, preserve full flux, and avoid the present accuracy regression. The research gate remains a useful improvement over independently validation-selected strong controls at equal cost. Tune this new design only on development/validation, freeze it separately, and use a **fresh** held-out cohort for a future final claim. The existing test results are untouched in this task. This diagnosis neither establishes a novel adaptive contribution nor guarantees publication acceptance.

## Checked artifacts

The proposed practical fix is now implemented in the [budget-gate stage](BUDGET_GATE.md). On development/validation only, direct fallback closes the gap where admitted and matches fixed direct with sixteen extra setup bytes. Five low-work caps still use adaptive and remain worse than the frozen fixed overall validation comparator; two additional PCG-only caps are not covered by either gated route. This follow-up does not turn the earlier diagnosis into evidence of adaptive superiority.

| Artifact | Contents |
| --- | --- |
| [Configuration](../configs/adaptive_gap_diagnostic.json) | Splits, original caps and offline intervention definitions |
| [Fits](../examples/adaptive_gap_fits.csv) and [summaries](../examples/adaptive_gap_summary.csv) | Frozen comparisons and explicitly unbudgeted interventions |
| [Regional diagnostics](../examples/adaptive_gap_sites.csv) | Local conditioning, response errors and proxy/correction comparisons |
| [Capacity fits](../examples/adaptive_gap_capacity.csv) and [summaries](../examples/adaptive_gap_capacity_summary.csv) | Flux-feasible oracle bounds in the actual retained source spaces |
| [Actions](../examples/adaptive_gap_actions.csv) and [paths](../examples/adaptive_gap_paths.csv) | Paid checkpoints, proxy values, isolated next-action gains and affordability |
| [Manifest](../examples/adaptive_gap_manifest.json) | Pre-run definition commit, exact processed IDs, unchanged production hashes and environment |
| [Verification](../examples/adaptive_gap_verification.json) | Cost, split, conservation, reference and frozen-validation replay audit |

All 63 tests pass. The seven numerical CSVs reproduce byte for byte in a second diagnostic run; the verification report also reproduces. Re-run the command into a separate folder and compare the files with the checked `examples/adaptive_gap_*.csv` copies. The run manifest is intentionally excluded from byte comparisons because timing and worktree status can differ. No production algorithm, task definition, frozen selection or existing test artifact changes in this stage.
