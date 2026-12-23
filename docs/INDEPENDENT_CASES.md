# Independent physical cases and frozen held-out evaluation

This stage replaces retrospective policy selection on the original physical case with a prespecified task split. The original case remains development evidence. We generate 4 new development tasks, 8 validation tasks and 20 held-out test tasks, each with 5 independent noise realizations. No test errors may enter tuning. This is numerical inverse reconstruction, with no neural-network training or external dataset.

## Protocol fixed before evaluation

The [protocol](../configs/poisson_2d_independent_protocol.json) fixes the generator, seeds, candidate grids, budgets, split and statistical rules. [Task definitions](../configs/poisson_2d_independent_tasks.json) record every physical instance. Source, sensor-layout, parameter, evaluation-location and noise seeds are disjoint between physical tasks. The source basis, 48-by-40 mesh, 20-element split, two-region topology, ridge coefficient and fourfold fine reference remain unchanged.

Conductivity contrast is log-uniform between 2 and 16, with randomized material orientation. Two independently signed modulation frequencies per side preserve positive conductivity. Source scales vary from 0.7 to 1.7. Sensor counts range from 250–400 on the left and 120–270 on the right; noise scales vary within the recorded ranges. Source coefficients and sensor locations change per task. The test set is sampled from this same prescribed family; it is not an out-of-distribution or real-application test.

Each task reserves 200 additional grid-node sensors per region, disjoint from the fitting observations. Their noise-free fine-reference values are evaluation targets only. Regional noisy fitting observations remain legitimate inference inputs on a new test task. Ground-truth fields, source coefficients and pooled answers remain unavailable to the online controller.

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
