# Why the low-work balanced routes remain inaccurate

This is a development/validation-only diagnosis of the [balanced gate](BALANCED_BUDGET_GATE.md). It separates the four-step local inverse error, rank-one response/interface limitation, source-space capacity, flux-repair side effects, and noise/model identifiability. No production solver, frozen policy, earlier artifact or held-out case is changed.

## Diagnostic definitions

Use all four development and eight validation tasks, five noisy repetitions and one separate zero-noise intervention per task. Keep material, sources, sensor positions, ridge and meshes unchanged for the zero-noise intervention. Analyze the three distinct low-work policies: classical sine-PCG/full-flux, public joint PCG, and coefficient-informed joint PCG. The seven low-work cap entries repeat these three numerical policies; do not count repetitions as new physical evidence.

For each public/coefficient rank-one family, compare the joint refit in the three response columns obtained at four PCG iterations, sixteen iterations, and exact inversion. Also refit in the span of all four intermediate iterates, at most twelve directions per region. These are **unbudgeted causal interventions**, not eligible replacements. Compute full-field oracle floors in the four-step and exact-response spaces using the existing flux-feasible map. The oracle uses the complete truth/pooled field and is not an online algorithm.

Compare classical PCG before and after full flux correction, then exact full-source classical solves at one, four and twelve ports. The uncorrected checkpoint is intentionally an **unbalanced diagnostic**, not a valid balanced competitor. Complete-source joint/pooled is the reference. Record local Hessian conditioning, diagonal-scaled conditioning, response residuals and errors, source error, physical/pooled field errors, full flux and joint projected stationarity.

Test an explicit source-model control to identify an affordable next change. Retain the public tensor frequencies `(x < 4, y <= 8)`, `(x < 8, y <= 8)`, or `(x < 8, y <= 12)`, giving 32, 64 or 96 coefficients per region, then solve that restricted inverse exactly with one, four or twelve public sine ports and full flux correction. Excluded coefficients are zero, and errors are measured against the **original full-source physical truth and pooled reference**. No true amplitude or sensor value selects the cutoff.

Coordinate restriction is an explicit modeling prior, not a faster exact solve of the original 192-coefficient inverse. It can introduce bias and lose source detail. The simulator has decaying tensor-frequency coefficients; any promising result is conditional on this distribution and needs broader source tests later.

## Cost interpretation

The coarse-source controls are diagnostic prototypes, not an installed gate or a newly validated final policy. Their numerical implementation restricts the existing local `A`, `B` and `d`, leaves `C`/`e` and the full flux constraint intact, and embeds the recovered coefficients back into 192 coordinates. It uses the original direct cost formula with the actual reduced source dimension and port count, plus public stiffness setup, full flux correction, and a sixteen-byte once-per-horizon model-choice command. The cutoff catalog is public/pre-agreed, like the existing sine-port catalog; no adaptive measurement or selection probe is used.

Index gathers/zero embedding are memory operations excluded under the original cost model. Common FEM/map/system preparation and reference evaluation remain excluded as before. No dense learned source-basis construction, unpriced SVD, oracle field fit or exact full-source reference calculation is charged as if it were part of a cheap control. Every prospective coarse control is separately priced against **all seven original low-work caps including setup**; oracle and diagnostic intervention overhead is not an online performance claim.

## Reproduction

With the pinned dependencies, run from the GitHub folder:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/diagnose_low_work.py --config configs/low_work_diagnostic.json --output-dir runs/low_work_diagnostic
python scripts/verify_low_work.py --output-dir runs/low_work_diagnostic
python -m unittest discover -s scripts -p "test_*.py"
```

Definitions and candidate grid were committed as **`70425a8`** before the clean reported run. Output includes all fits, regional conditioning/response errors, feasible-space oracle floors, seven-cap cost ledgers, task-median summaries and a provenance manifest. Noise repetitions are aggregated within physical tasks before averaging across tasks; the zero-noise intervention is one observation per task. Original production/helper fingerprints are checked and held-out roles rejected before context preparation.

The auditor verifies exact split/dataset coverage, source-space lower bounds, projected stationarity, balanced flux, pooled-reference agreement, hashes, and reproduction of 180 frozen noisy baseline fits. It independently reconstructs operation/wire quotes from source dimension, port count and the original cost formulas, rather than trusting the saved eligibility flags. It also regenerates task-level summaries.

## Findings

The clean run took **22.82 seconds** on Windows/Python 3.14.0/NumPy 2.3.4/SciPy 1.17.1 with one OpenBLAS thread. All **75 tests pass**, including four new cutoff/Galerkin, full-cutoff equivalence/full-flux, noise-only intervention and split-exclusion tests. Six numerical CSVs and the verification JSON reproduce byte for byte in a second run. Manifests retain the actual revision/worktree status and are excluded from byte comparisons because timing and status can differ.

### The low-work error is mainly a restricted-response problem, with inaccurate local solves

| Validation result | Noisy physical error | Zero-noise physical error | Oracle floor in the noisy source space |
| --- | ---: | ---: | ---: |
| Frozen classical PCG/full flux, one port, four iterations | 30.0008% | 30.0792% | See the shared public joint-response space below |
| Frozen public joint PCG, one response port, four iterations | 23.2340% | 23.2083% | 22.6899% |
| Frozen coefficient joint PCG, one response port, four iterations | 23.1599% | 23.1360% | 22.6648% |
| Complete-source joint/pooled reference | 2.3742% | 0.6677% | Not a low-work competitor |

Each four-step joint fit optimizes exactly in **three source-response directions per region**, generated from two coupling right-hand sides and one data-load right-hand side. The source has 192 coefficients per region. The joint coordinator still solves all 39 trace values and 39 flux multipliers: its limitation is the generated source-response space, not a trace restricted to a single node.

Even giving the optimizer the complete true field cannot get the public three-direction space below 22.69% validation error, close to its actual 23.23%. The coefficient-informed space has essentially the same limit. Better optimization **inside those same spaces** cannot approach the few-percent full-source reference. This is a numerical representation limit, not evidence that the measurements themselves forbid a good field fit.

Four local iterations also give a poor approximation to the inverse. Across noisy regional fits, median $\kappa_2(A)$ is $9.26\times10^5$, ranging from $2.53\times10^4$ to $7.44\times10^6$. Diagonal scaling reduces the median to $6.44\times10^4$ but leaves substantial coupling. Median public response residual $\|R-AX\|_F/\|R\|_F$ is **0.567**, and median error to the exact response is **0.967**. The coefficient family gives 0.573 and 0.966. A small projected solve residual does not imply that the full inverse has been solved.

### More iterations or exact narrow columns alone do not solve it

All intervention rows in this table are **unbudgeted diagnostics**. They are compared on validation tasks, with the same original data, ridge and physical truth.

| Intervention | Public response family | Coefficient response family |
| --- | ---: | ---: |
| Joint refit in four-step response columns | 23.2340% | 23.1599% |
| Joint refit in sixteen-step response columns | 16.1105% | 15.7549% |
| Joint refit in exact rank-one response columns | 14.9084% | 14.7693% |
| Oracle floor in exact rank-one response space | 12.9603% | 12.8710% |
| Retain all four intermediate iterates, up to twelve directions/site | 22.3809% | 22.2986% |

Exact inversion improves these narrow joint responses but leaves substantial error. Merely retaining more shallow-iteration columns makes a smaller improvement. Neither is the demonstrated low-cost solution. The next fix needs more useful source/interface coverage as well as a sufficiently accurate local calculation.

The classical route has an additional coupling issue: before full flux repair its public validation error is 23.1161%, with mean-of-task-median flux residual about $7.88\times10^{-3}$. Repair reduces flux to roundoff but changes the trace while keeping the inaccurate sources fixed, increasing field error to 30.0008%. The unrepaired field is **not** a valid balanced alternative. The joint refit in those same PCG source columns reaches 23.2340%, but retains the source-space floor above.

For classical public exact elimination, one port followed by full flux repair is even worse, at **52.0345%**. Four ports give 5.6554% and twelve give 2.3886%. Thus an exact local inverse with the old one-port coupling is not the required fix. Local accuracy and interface resolution must be changed together. The analogous coefficient exact one-port classical result is 52.2653%; it does not remove this failure.

Noise removal leaves the low-work errors almost unchanged, while substantially improving the complete-source reference. Measurement noise contributes to the final few-percent accuracy and source instability, but it does not explain the current 23–30% plateau.

### An affordable explicit source approximation points to the next fix

The predefined tensor controls keep 32, 64 or 96 source coefficients per site and use exact local elimination. All remain evaluated against the original 192-coefficient source data and fine physical field. These are **priced diagnostic controls**, not a replacement production gate.

| Public direct control | Development physical error | Validation physical error |
| --- | ---: | ---: |
| 96 source coefficients, one port | 39.4096% | 44.1810% |
| 96 source coefficients, four ports | 3.2028% | 6.0603% |
| 32 source coefficients, twelve ports | 3.3246% | 6.2035% |
| 64 source coefficients, twelve ports | 2.8249% | 5.5925% |
| **96 source coefficients, twelve ports** | **0.9888%** | **2.6240%** |
| Original 192 coefficients, twelve exact ports | 1.1873% | 2.3886% |

The promising control keeps x modes 0–7 and y modes 1–12, solves the resulting **96-by-96** local inverse accurately, and uses twelve public sine ports before full flux correction. It improves the task-median field error on **all four development and all eight validation tasks** against each of the three frozen low-work policies. Repeated comparisons share those same tasks and are not new independent samples.

The original 192-coefficient/twelve-port reference costs too much at the low-work cap. For the 96-coefficient control, the independent ledger gives:

| Charged item | Bytes | Modeled local products |
| --- | ---: | ---: |
| Public stiffness setup plus model-choice command | 12,496 | 18,252 |
| Each exact restricted fit, including full flux correction | 6,824 | 1,623,232 |
| One-fit total | **19,320** | **1,641,484** |
| Five-fit total | **46,616** | **8,134,412** |

This fits **all seven original low-work caps**, including the tightest five-fit byte allowance of 46,920 and product allowance of nine million. It uses more work than the old 1.260m-product one-fit PCG route but stays below 1.8m and greatly improves the field fit. All 4,536 control/cap records, covering the complete predeclared grid and noiseless interventions, pass their own static cost checks. This count is repeated pricing evidence, not thousands of independent experiments.

The gain is not source truncation alone: the 96-coefficient one-port control is still inaccurate. Coarsening saves enough local work to make a wider, accurately solved interface affordable. It also changes the model and regularization effect. Do not report it as an exact solution of the original full-source inverse or as a new adaptive-policy advantage.

The 96/twelve-port control's zero-noise validation error is **2.0174%**, versus 0.6815% for the original exact twelve-port model. This exposes real truncation bias. Its noisy source-coefficient error is **0.6527 relative norm**, and the noiseless value is 0.4696: accurate temperature fields do not establish accurate recovery of all source details. Its error to the original noisy pooled field is 2.9756%, so original pooled equivalence is intentionally not the model's target.

## Next fix to implement

The proposed route is now implemented in the separate [version-three gate](COARSE_BUDGET_GATE.md). Its seven low-work caps reproduce the priced control at 2.6240% validation field error, retain the full-source route at fourteen higher-work caps, and include an identical fixed coarse comparator. The original diagnosis, its grids and its archived results remain unchanged.

Add an **explicit source-coarsened direct route** to a new version of the budget gate: the 96-coefficient tensor model with twelve public ports is the concrete development/validation candidate. Keep the original full-source problem and solver as references. This diagnosis includes a working numerical control and complete cost forecast, but does not alter the installed gate, its frozen selection or earlier experiments.

The implementation should:

1. Declare the source cutoff as a model choice in the public catalog and results, with omitted coefficients recorded as zero. Use only configuration/cost metadata to admit it; do not use a full-field oracle online.
2. Restrict local matrices by the agreed coordinate indices, price the actual source dimension and port rank, pay stiffness/flux/model-choice setup and messages, and preserve the complete weak flux constraint. Verify a minimal execution path matches this control's numerical result and charged costs without running the diagnostic's other reference computations.
3. Check complete-interface agreement against an independently pooled **restricted-model** reference. Continue measuring field and source error against the original full-source truth; do not replace the data generator by a truncated truth or claim original 192-coefficient pooled equivalence.
4. Compare the whole predefined coarse grid and old strong controls on validation before freezing a new version. Retain the full-source route where affordable. Add development stress cases with stronger omitted x-frequency content, since the present generator's decaying coefficients favor this prior. Keep those stress results separate from the current tables.

This is a model/solver allocation fix and an important missing **fixed baseline**. Tensor truncation and exact restricted elimination do not by themselves establish novelty. A future allocation claim must beat strong controls that include this option, use a separately frozen policy and a **fresh** held-out cohort. Current reused validation results identify a next direction; they do not provide new unbiased generalization evidence.

## Correctness, coverage and checked artifacts

There are 2,232 numerical fit/intervention records on sixty noisy datasets plus twelve zero-noise interventions; 288 regional diagnostics, 288 capacity bounds, and 4,536 cost records. The 144 pre-repair records are intentionally unbalanced diagnostics. All other 2,088 records meet the full-flux tolerance; their maximum residual is $8.98\times10^{-14}$. Complete-source joint agrees with pooled within $3.78\times10^{-12}$, and maximum projected joint source residual is $7.41\times10^{-17}$. Original algorithms, gate policies, earlier artifacts and held-out files remain unchanged.

| Artifact | Contents |
| --- | --- |
| [Configuration](../configs/low_work_diagnostic.json) | Fixed interventions, source cutoffs, ports, noise control and split scope |
| [Fits](../examples/low_work_diagnostic_fits.csv) and [summaries](../examples/low_work_diagnostic_summary.csv) | Frozen anchors, offline interventions, original-reference metrics and priced coarse controls |
| [Regional diagnostics](../examples/low_work_diagnostic_sites.csv) | Original/scaled conditioning and four-/sixteen-step response errors |
| [Capacity bounds](../examples/low_work_diagnostic_capacity.csv) and [summaries](../examples/low_work_diagnostic_capacity_summary.csv) | Full-flux feasible source-space floors using unavailable full-field information |
| [Cost ledger](../examples/low_work_diagnostic_costs.csv) | Every coarse control at every low-work cap, including setup and model command |
| [Manifest](../examples/low_work_diagnostic_manifest.json) and [verification](../examples/low_work_diagnostic_verification.json) | Clean definition commit, exact task IDs, hashes, independent quote checks and paired development/validation comparisons |

For reproduction, run again into `runs/low_work_diagnostic_replay`, audit that directory, and compare its six CSVs plus `low_work_diagnostic_verification.json` with the checked examples. Do not rerun or tune on held-out artifacts for this diagnosis.
