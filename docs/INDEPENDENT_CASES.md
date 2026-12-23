# Independent physical cases and frozen held-out evaluation

This stage replaces retrospective policy selection on the original physical case with a prespecified task split. The original case remains development evidence. We generate 4 new development tasks, 8 validation tasks and 20 held-out test tasks, each with 5 independent noise realizations. No test errors may enter tuning. This is numerical inverse reconstruction, with no neural-network training or external dataset.

## Protocol fixed before evaluation

The [protocol](../configs/poisson_2d_independent_protocol.json) fixes the generator, seeds, candidate grids, budgets, split and statistical rules. [Task definitions](../configs/poisson_2d_independent_tasks.json) record every physical instance. Source, sensor-layout, parameter, evaluation-location and noise seeds are disjoint between physical tasks. The source basis, 48-by-40 mesh, 20-element split, two-region topology, ridge coefficient and fourfold fine reference remain unchanged.

Conductivity contrast is log-uniform between 2 and 16, with randomized material orientation. Two independently signed modulation frequencies per side preserve positive conductivity. Source scales vary from 0.7 to 1.7. Sensor counts range from 250–400 on the left and 120–270 on the right; noise scales vary within the recorded ranges. Source coefficients and sensor locations change per task. The test set is sampled from this same prescribed family; it is not an out-of-distribution or real-application test.

Each task reserves 200 additional grid-node sensors per region, disjoint from the fitting observations. Their noise-free fine-reference values are evaluation targets only. Regional noisy fitting observations remain legitimate inference inputs on a new test task. Ground-truth fields, source coefficients and pooled answers are used only for evaluation and are not read by controller decisions.

## Validation and resource eligibility

Validation evaluates the original rank/iteration grids for classical PCG/Jacobi/Cholesky controls with full flux balance, plain fixed joint PCG, single-upload retained PCG and single-upload incremental-factor PCG. The exact full direct control also runs without an unnecessary flux correction. Adaptive candidates combine the two interface families with local-priority multipliers 0.5, 1 and 2. The multiplier scales the local score in both the local-first guard and the normalized action comparison. Priority 1 preserves the earlier algorithm.

For every original cap, validation selects **one fixed choice per method group** and one overall fixed comparator from the combined fixed pool. The objective is the mean over validation tasks of their five-noise median relative field error to physical truth. No pooled-error oracle selects test policies. Ties at 12 decimal places favor priority 1 where applicable, then lower certified total bytes/work, then the recorded candidate ID.

Fixed candidates must have a data-independent cost certificate covering their full schedule, final factor/recovery, message and setup. Retained-history certificates maximize basis/factor allowances over all possible previous widths; this is more conservative than the earlier retrospective maximum observed across five noises. Sensor trace-Hessian setup uses the maximum declared sensor count. Adaptive candidates need a universally affordable initial checkpoint and remain capped at each subsequent action. All methods retain the original 30 byte/work cap combinations, one/five-fit setup horizons and prior cost-model exclusions. Setup is refreshed per physical task and shared only over its repeated noises.

Selections must be committed before testing. Test execution checks the committed selection, protocol/task hashes, algorithm hashes and clean tree. No rank, family, iteration count or priority is changed using test errors. There is no fallback or reselection on test cases. Infeasible combinations are reported explicitly. Fixed computations reused while enumerating budget comparisons are still priced as independent deployed fits.

## Primary comparison and uncertainty

The primary cap is five fits with 30,000 bytes and six million modeled local products per fit, including amortized setup. The primary comparison is adaptive versus the overall validation-selected fixed policy. Each test task contributes the median physical field error across its five noise realizations. We report their paired mean difference, adaptive minus fixed, and a 95% percentile bootstrap interval using 10,000 resamples of the **20 tasks**. Noises are not independent statistical units.

We also report relative improvement of the task-mean errors, $1-\overline e_A/\overline e_F$. A positive practical-advantage claim requires all 20 tasks to be paired and the lower 95% bootstrap bound to exceed a prespecified 1% improvement. Other caps/comparators are exploratory; their intervals do not imply multiplicity-adjusted confirmatory findings. Twenty synthetic tasks support only a limited in-family assessment.

Secondary outputs include error to pooled, source error, reserved-sensor RMSE, full flux, actual setup/online work and bytes, feasibility coverage and full-interface agreement with pooled. Tuning runtime is offline experimental cost, reported separately from per-fit deployment caps. Candidate evaluation uses all five validation noises and task-level summaries.

## Reproduce stages

From the GitHub repository root with the pinned CPU environment:

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_independent.py --phase generate --protocol configs/poisson_2d_independent_protocol.json --tasks configs/poisson_2d_independent_tasks.json
python scripts/poisson_2d_independent.py --phase development --protocol configs/poisson_2d_independent_protocol.json --tasks configs/poisson_2d_independent_tasks.json --output-dir runs/independent
python scripts/poisson_2d_independent.py --phase validation --protocol configs/poisson_2d_independent_protocol.json --tasks configs/poisson_2d_independent_tasks.json --selection configs/poisson_2d_independent_selected.json --output-dir runs/independent
~~~

Commit the source/protocol/tasks before validation, then commit the produced selection before testing. For a fresh checkout reproducing the published test, use the already committed selection rather than overwriting it:

~~~powershell
python scripts/poisson_2d_independent.py --phase test --protocol configs/poisson_2d_independent_protocol.json --tasks configs/poisson_2d_independent_tasks.json --selection configs/poisson_2d_independent_selected.json --output-dir runs/independent
python -m unittest discover -s scripts -p "test_*.py"
~~~

To independently reproduce validation without replacing the frozen selection, give `--selection runs/validation_replay/selected.json` and a separate output directory, then compare its `registry` and `selections` with the committed file. Test-phase manifests record code revision, clean state, all input/output hashes, dependency versions and elapsed runtime. Strict numeric CSV reproduction is checked in the recorded environment; BLAS/platform changes can affect roundoff.

Run `python scripts/verify_independent_cases.py --output-dir runs/independent` after all phases to audit the split, committed choices, byte fingerprints, caps, reference checks and task-paired statistics. For test-only reproduction from a fresh checkout, use the committed task definitions and selection. Generating or replacing either definition is a separate experiment step.

## Frozen choices and execution provenance

The protocol and 32 task definitions were committed as `72e3630` before evaluation. Canonical LF JSON writing was corrected before the completed validation run at `be55f49`; an earlier validation pass was interrupted for this I/O correction. No physical distribution, split or candidate grid changed. The completed validation searched 584 fixed candidates and six adaptive settings on eight physical tasks and produced 6,112 task/candidate records.

The original selection was committed as `21c8cd3` before testing. At the primary cap it chose public sine ports with adaptive priority 2. The overall fixed choice is rank-12 low-sine Cholesky elimination followed by full flux correction. Fixed joint, retained and incremental choices use rank one and iteration target 16, with their respective declared local schedules. At the larger five-fit 64,000-byte/24-million-product-per-fit cap, validation chose coefficient-informed adaptive priority 2 and rank-16 Cholesky as the overall fixed comparator.

The first test attempt stopped on a direct-only evaluator dispatch bug before emitting a task report or result CSV. The unused iterative helper was called with an empty iteration list even though the direct Cholesky result had already been computed. A one-line guard fixes that case, and a regression test checks equivalence with the validation Cholesky computation. Algorithm fingerprint keys were also made portable. These evaluator/provenance corrections were committed as `d54a2f1` before the completed held-out run.

The [frozen selection](../configs/poisson_2d_independent_selected.json) retains the original selection commit/hash and an explicit `evaluation_patch` record. Its registry, all choices, validation risks, task definitions and validation evidence are unchanged. The auditor compares these objects with the original committed file, verifies the old validation code fingerprints and the corrected execution fingerprints, and rejects any unrecorded changes. No test metric entered either tuning or the correction.

The development and validation manifests conservatively report nonclean worktree flags from an index/newline state. The auditor checks the actual bytes of **every relevant input and algorithm against the recorded commits**, rather than rewriting those flags. All relevant bytes match. The completed test and its replay began from clean committed trees. The manifests preserve the distinction.

## Held-out result: the primary advantage criterion fails

All 20 test tasks and their five noise realizations were evaluated with the frozen choices. The primary cap allows 150,000 total bytes over five fits and six million local products per fit, including setup. The endpoint is the mean of task-level five-noise median relative physical field errors.

| Validation-selected method | Mean physical field error | Mean reserved-sensor relative RMSE | Mean relative source-coefficient error | Mean total bytes | Mean modeled products |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive row reuse, public ports, priority 2 | 16.2141% | 17.0906% | 8.5527 | 104,720 | 28.643 million |
| Overall fixed / classical Cholesky, rank 12, full balance | 1.9372% | 2.0342% | 0.8840 | 46,600 | 27.778 million |
| Fixed joint PCG, rank 1, target 16 | 17.4246% | 18.3136% | 7.4190 | 53,340 | 21.037 million |
| Fixed retained PCG, rank 1, target 16 | 16.2141% | 17.0906% | 8.5527 | 91,260 | 25.670 million |
| Fixed incremental PCG, rank 1, target 16 | 16.2141% | 17.0906% | 8.5527 | 91,260 | 25.618 million |

The fixed overall comparator wins on **all 20 primary test tasks**. Adaptive minus fixed mean physical error is **14.2769 percentage points**, with a task-paired 95% bootstrap interval of **[10.8190, 18.3616] percentage points**. Adaptive error is about 8.37 times the fixed error. The prespecified positive 1% practical-improvement criterion is not met.

Adaptive improves on the separately validation-selected fixed joint PCG control on 18 tasks and loses on two; its exploratory paired error-difference interval is [-1.9291, -0.6377] percentage points. It ties the retained and incremental fixed schedules on all primary tasks at the comparison tolerance, while paying more bytes and work. This narrower component comparison does not establish advantage over strong classical controls.

Across all 15 budgets where adaptive initialization is universally affordable, its mean physical error is higher than the validation-selected overall fixed comparator. At five fits with 320,000 total bytes and 24 million products per fit, adaptive mean error is 11.9847% versus 1.9347% for the frozen fixed comparator. All other budget/comparator intervals are exploratory. Test cases were never used to choose a new winner, rank or priority.

The source error is a coefficient-norm ratio and can exceed one. Its large value shows that accurate source identification is not achieved by the current method, even when the numerical constraints are satisfied. Field fitting and full flux balance alone do not certify inverse source accuracy.

## Coverage, checks and reproducibility

The 32 tasks provide 160 unique noisy observation datasets containing 82,955 generated readings. They reserve 12,800 reference sensor locations across tasks. Repeating methods and budgets does not create additional independent physical cases.

There are 18,000 test method/budget/noise records. Of these, 10,200 are eligible successful fits and 7,800 explicitly record that no certified validation-eligible candidate exists in the searched grid at that cap. There are no selected-policy execution or certificate failures and no cap violations. Adaptive, joint, retained and incremental methods are eligible at 15 cap combinations; the classical and overall fixed methods are eligible at 21. Every eligible combination has all 20 tasks and five paired noises. Infeasible combinations remain in the artifacts.

The maximum full flux residual over eligible test fits is $2.87\times10^{-15}$. Across all 160 development/validation/test reference checks, the complete-source full-interface solver agrees with pooled within $3.80\times10^{-12}$ relative field error, below the prespecified $10^{-9}$ tolerance. These are solver-correctness findings; the performance criterion still fails.

All 60 tests pass. A second held-out run reproduces all four numerical test CSVs byte for byte; a separate development replay reproduces its three numerical CSVs. The validation selection is exactly reconstructed from the saved validation evidence without test metrics. The completed validation run took about 295 seconds and the completed test about 51 seconds in the recorded Windows/Python 3.14.0/NumPy 2.3.4/SciPy 1.17.1 environment with one OpenBLAS thread. These phase timings exclude the interrupted attempts and are not deployment runtime claims.

| Checked artifact | Contents |
| --- | --- |
| [Task definitions](../configs/poisson_2d_independent_tasks.json) and [protocol](../configs/poisson_2d_independent_protocol.json) | Exact case parameters, disjoint seeds, budgets and decision rules |
| [Frozen selection](../configs/poisson_2d_independent_selected.json) | Candidate registry, per-cap choices, validation risks and patch provenance |
| [Validation records](../examples/poisson_2d_independent_validation.csv) | 6,112 task/candidate aggregates and cost certificates; `*` marks fixed candidates shared across caps |
| [Validation references](../examples/poisson_2d_independent_validation_references.csv) | Full-interface agreement for 40 validation noise fits |
| [Test fits](../examples/poisson_2d_independent_test_fits.csv) | All 18,000 eligible/infeasible records, errors and actual charged costs |
| [Task summaries](../examples/poisson_2d_independent_test_tasks.csv) | Five-noise medians, coverage and total costs for 3,600 task/method/cap entries |
| [Paired statistics](../examples/poisson_2d_independent_test_statistics.csv) | 150 task-paired comparisons with intervals and primary flag |
| [Pooled test references](../examples/poisson_2d_independent_test_pooled.csv) | 100 physical/source/reference checks and reserved-sensor errors |
| [Development fits](../examples/poisson_2d_independent_development_fits.csv), [summaries](../examples/poisson_2d_independent_development_tasks.csv), [references](../examples/poisson_2d_independent_development_pooled.csv) | Four-task development smoke experiment |
| [Validation manifest](../examples/poisson_2d_independent_validation_manifest.json), [test manifest](../examples/poisson_2d_independent_test_manifest.json), [development manifest](../examples/poisson_2d_independent_development_manifest.json) | Source revisions, flags, environment and hashes |
| [Verification](../examples/poisson_2d_independent_verification.json) | Split, frozen-choice, commit-byte, cost, conservation and statistical audit |

## Interpretation and next research gate

The independent assessment is complete and negative for the primary adaptive-advantage claim. It supports the implementation's correctness and exposes an allocation/performance limitation in the current two-region linear setting. It does not establish novelty, ICML readiness, real-application utility or generalization to other geometries, more sites or neural models.

Further development should use development/validation data to investigate why the current actions and proxies fail to beat a strong fixed solve. Do not retune using these reported test errors and then call the same cases unseen. They remain useful regression/reproduction cases; any new final performance claim informed by these findings needs a fresh held-out cohort and a separately frozen protocol.
