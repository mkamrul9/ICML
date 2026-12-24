# Reproduction guide

## Current artifacts

The [joint source and interface guide](JOINT_PCG_2D.md) reproduces simultaneous constrained fitting in local PCG source spaces. It links to per-fit results, fixed joint controls, matched-cap summaries and decision logs. The [data protocol](DATA_PROTOCOL.md) records the generated measurements, paired noise seeds and later training plan.

The [PCG flux balance guide](CONSERVATIVE_PCG_2D.md) reproduces the full and projected trace corrections at the original hard-case caps. It describes how setup and correction are charged and links to per-fit, fixed-policy, and matched-cap CSVs with field error and flux residuals.

The [preconditioned CG guide](ADAPTIVE_PCG_2D.md) reproduces the harder benchmark with the stronger local solver. It explains the symmetric interface equations, setup accounting, local CPU profiling and the paired comparisons against Jacobi, fixed CG and direct Cholesky.

The [local-first widening guide](ADAPTIVE_LOCAL_FIRST.md) uses the existing hard-case configuration and caps to compare guarded reuse, the original reuse policy, and the fixed controls. It links to the paired errors, traffic totals and logged widening decisions.

The [harder 2D benchmark guide](POISSON_2D_HARD.md) defines the 192-coefficient local blocks, fine-grid reference, setup-aware caps and CPU timing command. It links to the equality checks, per-fit results, decision traces and matched comparisons. The timing command reports nondeterministic wall time separately from the checked CSVs.

The [adaptive interface reuse guide](ADAPTIVE_INTERFACE_REUSE.md) reproduces cached uploads and their comparison against the full-upload controller at the original caps. It explains when entries remain valid and links to per-fit, per-decision, summary and paired comparison outputs.

The [adaptive budget guide](ADAPTIVE_2D.md) reproduces the local-work versus interface-width controller, including setup, control, probe and checkpoint traffic. It links to the per-fit results, detailed decision trace and the comparison at equal byte and modeled local work caps.

The [coefficient-informed basis guide](COEFFICIENT_PORTS_2D.md) reproduces fixed port construction and compares the original policies at matched per-fit payloads and total byte caps. It links to the checked results, setup spectrum and cap comparison. Its optional timing flag reports local setup latency separately from the deterministic outputs.

The [variable conductivity guide](POISSON_2D_MODULATED.md) runs the same 2D inverse solvers and fixed budgets with material properties varying along the interface. It documents the nested forward reference, pooled agreement checks, and four checked CSVs. Run the 40-test repository suite after installing the pinned 2D dependencies.

The [fixed budget guide](FIXED_BUDGETS_2D.md) gives the CPU commands, definitions of byte and local work counts, and the scope of the fixed-precision, fixed-mode and inexact-elimination controls. Compare the run with [all seeds](../examples/poisson_2d_fixed_budgets.csv) and the [noisy contrast summary](../examples/poisson_2d_fixed_budgets_summary.csv).

The [2D Poisson baseline guide](POISSON_2D.md) provides setup commands with pinned CPU dependencies, the mesh-refinement protocol, and expected pooled/full-interface agreement. The checked outputs are [inverse fits](../examples/poisson_2d.csv) and [forward refinement](../examples/poisson_2d_refinement.csv). Install the 2D dependencies to run the full repository test suite.

The [1D Poisson baseline guide](POISSON_BASELINES.md) specifies the inverse problem, three reference solvers, byte accounting and expected results. It uses the same standard-library Python environment as the diagnostic below. Run the baseline from the repository root and compare with [its checked example](../examples/poisson_1d.csv).

~~~sh
python scripts/poisson_1d.py --config configs/poisson_1d.json --output runs/poisson_1d.csv
~~~

## Two-strip diagnostic

The executable diagnostic is a deterministic analytical experiment with three synthetic traces, four mode budgets and three policies. It has no third-party dependencies. It was verified on Windows with CPU Python 3.14.0. Python 3.11 or newer is supported by the code.

From the repository root:

~~~sh
python scripts/interface_diagnostic.py --config configs/interface_diagnostic.json --output runs/interface_diagnostic.csv
python -m unittest discover -s scripts -p "test_interface_diagnostic.py"
~~~

Expect 36 diagnostic data rows and three passing diagnostic tests. Compare the diagnostic run against [the checked example](../examples/interface_diagnostic.csv). Numerical comparisons should allow floating-point rounding at the printed precision. The diagnostic tests cover independent quadrature of the field energy, the encoding and decoding of signed coefficients with mode indices, and the difference between trace and field error rankings.

## What the diagnostic calculates

Each subdomain is a strip of width L and unit height with constant positive conductivity a. Set the three outer edges of a strip to zero and prescribe the interface trace using sqrt(2) sin(n π y) modes. Using the coordinate x from the strip's outer edge to its interface, each trace coefficient multiplies sinh(n π x) / sinh(n π L) inside the strip. Orthogonality and integration by parts give the squared energy of a trace error coefficient e_n as a n π coth(n π L) e_n² in that strip. Add the energies over the two strips and take the square root. Relative trace error uses the ordinary L2 norm on the interface. Relative field energy error uses the conductivity-weighted gradient norm on the two extensions.

The reference trace is a fixed, known input used to evaluate the encoder. Prescribing a trace does not enforce balance of the two outward fluxes. The calculation models how a trace perturbation propagates into two local harmonic extensions. It excludes inverse recovery, neural optimization, iterative convergence, and the cost of learning an interface basis.

The format uses one unsigned 32-bit count and, per retained mode, an unsigned 32-bit mode index and a 64-bit float. For k retained modes the reported payload is exactly 4 + 12k bytes in one direction, measured from the serialized message. All three policies use the same format. In a deployed fixed-basis policy the indices could be implicit. The example excludes network framing, versioning, basis negotiation and replies. Include those costs for later comparisons where they are part of the protocol.

## Verified example

For the balanced mixed-mode case, the 28-byte magnitude policy keeps modes 1 and 5 and gives relative field energy error 0.5336. The energy oracle keeps 5 and 8 and gives 0.5082 at the same encoded size, while relative trace L2 error increases from 0.4770 to 0.7655. The smooth case has identical rankings at that budget. In the contrasting two-strip case, the oracle and magnitude policy select the same two modes. The oracle has access to the complete reference trace and exact weights, so the result is a demonstration of the metric trade-off. A distributed allocation rule would need a separate comparison.

## Record for future training runs

Store versioned configurations and generation scripts in the repository, with training outputs in ignored `runs/`. When the first training entry point is added, include its environment lock, Python and framework versions, and a CPU smoke configuration. Use local generated sensors for the reference tasks. For imported datasets or baselines, record origin, version, license, checksum and exact preprocessing or integration steps. Save per-run provenance alongside the metrics.

| Record | Minimum information |
| --- | --- |
| Code and config | Git revision, dirty working tree flag, exact command, config digest and resolved config |
| Task and split | Geometry, PDE and coefficient field, generator version, separate split and noise seeds, reference solver tolerance, train/validation/test sensor access |
| Training | Method, model architecture and parameter count, initialization seed, optimizer and settings, local steps, stopping policy and dependency lock |
| Compute | Device, framework version, numeric precision, local work counters and measured wall time |
| Communication | Individual payload bytes with direction, message type and endpoints, setup costs, total bytes and rounds |
| Evaluation | Per-seed field, sensor, source and interface errors, reference provenance and result aggregation command |

Keep the tables and plots derivable from immutable run artifacts and scripts. For the final paper, rerun the documented command from a clean checkout and compare reported figures with outputs from a second machine or coworker.

## Joint action diagnostic

The [counterfactual diagnostic](JOINT_ACTION_DIAGNOSTIC.md) replays every original joint fit and decision, then evaluates affordable alternative actions using isolated caches. Run `python scripts/poisson_2d_joint_actions.py --config configs/poisson_2d_joint_action_diagnostic.json --output-dir runs/joint_actions` with the pinned environment and one OpenBLAS thread. Its three CSVs and manifest have checked copies in `examples/`. Reference-aware branch work is offline diagnostic overhead and is excluded from online performance claims. The diagnostic stage had 42 passing tests; the subsequent stopping-guard stage has 44.

## Joint terminal-expansion guard

The [stopping-guard guide](JOINT_TERMINAL_EXPANSION.md) gives the revised CPU command using `configs/poisson_2d_hard_joint_terminal.json`. Keep the original physical, budget and port configurations. Run `python scripts/verify_joint_terminal.py --output-dir runs/joint_terminal` after the benchmark to validate hashes, setup-inclusive caps, all fixed controls and terminal-action trajectories, and to regenerate comparison and expansion CSVs. Checked outputs and provenance are in `examples/` under prefix `poisson_2d_hard_joint_terminal_pcg_`. All six numerical CSVs reproduced byte for byte; all 44 tests passed. The [data protocol](DATA_PROTOCOL.md) explains current generated measurements and the planned independent task splits.

## Retained source directions

The [retained-direction guide](JOINT_RETAINED_DIRECTIONS.md) gives the complete CPU command with `scripts/poisson_2d_joint_retained.py` and `configs/poisson_2d_hard_joint_retained.json`. Keep the original physical, budget and port configurations and one OpenBLAS thread. Run `python scripts/verify_joint_retained.py --output-dir runs/joint_retained` after the benchmark. It checks input/output hashes, setup-inclusive caps, source-width packets, every accepted source-space extension, objective progress and conservation; it also independently reconstructs the selected single-upload fixed retained policies. Checked files in `examples/` use prefix `poisson_2d_hard_joint_retained_pcg_`. All seven numerical CSVs reproduce byte for byte and all 48 tests pass. The previous configurations and checked controls remain reproducible.

## Cached factor rows

The [factor-row guide](JOINT_FACTOR_ROWS.md) gives the CPU command with `scripts/poisson_2d_joint_rows.py` and `configs/poisson_2d_hard_joint_rows.json`. It retains the original physical, budget and port configurations and uses one OpenBLAS thread. Run `python scripts/verify_joint_rows.py --output-dir runs/joint_rows` after the benchmark. It replays every cached checkpoint against freshly recomputed full uploads, checks exact old-row prefixes and versioned byte counts, validates original setup-inclusive caps, and independently rebuilds the selected fixed incremental controls. Checked artifacts in `examples/` use prefix `poisson_2d_hard_joint_rows_pcg_`; all nine CSVs replay byte for byte and all 53 tests pass. The per-fit reuse ledger labels full-upload counterfactuals separately from eligible fixed baselines.

## Maximum-site adequacy check

Run `python scripts/site_adequacy.py --output-dir runs/site_adequacy` and `python scripts/verify_site_adequacy.py --output-dir runs/site_adequacy` with pinned dependencies and one OpenBLAS thread. The [guide](SITE_ADEQUACY.md) documents threshold-two maximum-site scoring at the same check price, all thirty original budgets, development stress only and twelve methods including the pooled control. All 87 tests pass; four numerical CSVs and the verification JSON replay byte for byte. Old source/control records reproduce unchanged. The detector fixes the six observed misses; extra expansions cost more and fixed wider solvers can remain better. No validation/test cases or threshold tuning are used.

## Diagnose adequacy-check misses

Run `python scripts/diagnose_adequacy_misses.py --output-dir runs/adequacy_miss` and `python scripts/verify_adequacy_misses.py --output-dir runs/adequacy_miss` with one OpenBLAS thread and pinned dependencies. The [guide](ADEQUACY_MISSES.md) explains sixty development stress fits, per-site pooling identities, a deterministic sensor split and offline noise/signal references. Two CSVs and the verification JSON reproduce byte for byte; all 85 tests pass. A maximum-site check is identified as the next same-traffic fix, but production checks/policies remain unchanged. No validation/test contexts are used.

## Paid source-model adequacy experiment

Run `python scripts/coarse_adequacy.py --output-dir runs/coarse_adequacy`, then `python scripts/verify_coarse_adequacy.py --output-dir runs/coarse_adequacy`, with pinned dependencies and one OpenBLAS thread. The [guide](COARSE_ADEQUACY.md) specifies the fixed sensor-only threshold, paid check/expansion protocol, all thirty budgets and eleven methods on development stress only. All 84 tests pass; four numerical CSVs repeat byte for byte. The heuristic misses six of twenty strong-stress noisy fits and cannot expand at the smallest caps. References and prior policies remain unchanged; this is not a new held-out performance claim.

## Omitted-mode development stress

Run `python scripts/coarse_stress.py --output-dir runs/coarse_stress` and `python scripts/verify_coarse_stress.py --output-dir runs/coarse_stress` with pinned dependencies and one OpenBLAS thread. The [stress guide](COARSE_STRESS.md) specifies norm-preserving 1×/4×/16× omitted-mode amplification on four development parents, unchanged noise/material/sensor settings and all thirty setup-inclusive budgets. Five CSVs and verification JSON replay byte for byte; all 82 tests pass. No validation/test context or policy tuning is used. Checked outputs use `examples/coarse_stress_`.

## Explicit coarse-source gate route

The [version-three gate guide](COARSE_BUDGET_GATE.md) documents the installed 96-coefficient/twelve-mode option, model scope and fixed comparators. Run `python scripts/coarse_budget_gate.py --phase run --output-dir runs/coarse_budget_gate`, then `python scripts/verify_coarse_budget_gate.py --output-dir runs/coarse_budget_gate`, with pinned dependencies and `OPENBLAS_NUM_THREADS=1`. Use its committed policy; `--phase freeze` is a separate definition step. Four development/eight validation tasks use all thirty original caps. Seven numerical CSVs and the verification JSON replay byte for byte; copies use `examples/coarse_budget_gate_`. All 80 tests pass. Full-interface agreement is verified against a separately pooled restricted model, while main errors retain the original full-source truth. Earlier scripts/policies/artifacts and held-out cases remain unchanged.

## Low-work causal diagnosis and source-model controls

The [diagnostic guide](LOW_WORK_DIAGNOSIS.md) gives the full intervention grid, model-prior scope and accounting. Run `python scripts/diagnose_low_work.py --output-dir runs/low_work_diagnostic`, then `python scripts/verify_low_work.py --output-dir runs/low_work_diagnostic`, with pinned dependencies and `OPENBLAS_NUM_THREADS=1`. It filters to four development/eight validation tasks, compares five noises plus one zero-noise intervention per task, and prices nine predefined coarse controls at the seven original low-work caps. Oracle/exact-response interventions remain unbudgeted and clearly labeled. Six CSVs and the verification JSON reproduce byte for byte; checked files use `examples/low_work_diagnostic_`. All 75 tests pass. The source-coarsened route is recommended, not integrated into a production gate. Existing policies, solvers, artifacts and held-out data remain unchanged.

## Balanced low-work PCG/joint fallback

The [balanced-gate guide](BALANCED_BUDGET_GATE.md) adds the frozen balanced PCG and joint choices with their own setup/fit quotes. Run `python scripts/balanced_budget_gate.py --phase run --output-dir runs/balanced_budget_gate`, then `python scripts/verify_balanced_budget_gate.py --output-dir runs/balanced_budget_gate`, with the pinned environment and one OpenBLAS thread. Use the committed version-two policy; `--phase freeze` is a separate definition step. The four development/eight validation tasks use all thirty original caps. Four CSVs and the verification JSON reproduce byte for byte; checked copies use `examples/balanced_budget_gate_`. All 71 tests pass. All twenty-one fixed-eligible caps now reproduce the fixed result plus sixteen setup bytes, while low-work accuracy remains limited. The earlier direct-only gate, original frozen algorithms and held-out artifacts remain unchanged and reproducible.

## Budget gate and batched direct fallback

The [budget-gate guide](BUDGET_GATE.md) describes the committed metadata-only policy and branch-specific setup. Run `python scripts/budget_gate.py --config configs/budget_gate.json --phase run --output-dir runs/budget_gate`, then `python scripts/verify_budget_gate.py --output-dir runs/budget_gate`, with pinned dependencies and one OpenBLAS thread. Use the committed policy; regeneration with `--phase freeze` is a separate definition step. The runner uses only the four development/eight validation tasks at all thirty original caps. Four CSVs and the audit report reproduce byte for byte; copies use `examples/budget_gate_`. All 67 tests pass. Direct fallback matches fixed direct plus sixteen setup bytes; low-work adaptive and uncovered PCG caps remain explicit. A normal Git clone is required for the helper-code commit audit. Old algorithms, frozen selections and test artifacts stay unchanged.

## Adaptive gap diagnosis (development and validation only)

The [diagnostic guide](ADAPTIVE_GAP_DIAGNOSIS.md) documents the structural source-space limitation, local response accuracy, controller forks and next implementation gate. Run `python scripts/diagnose_adaptive_gap.py --config configs/adaptive_gap_diagnostic.json --output-dir runs/adaptive_gap`, followed by `python scripts/verify_adaptive_gap.py --output-dir runs/adaptive_gap`, with pinned dependencies and `OPENBLAS_NUM_THREADS=1`. The script filters to twelve development/validation tasks before preparation and never opens held-out result files. Offline interventions and field-oracle bounds are labeled unbudgeted. Seven numerical CSVs and the verification report replay byte for byte; checked copies use `examples/adaptive_gap_`. The clean definition commit is recorded in the manifest. All 63 tests pass, including three added split/map/full-source checks. Production code and frozen selections stay unchanged.

## Independent physical cases and frozen test evaluation

The [independent-case guide](INDEPENDENT_CASES.md) gives generation, development, validation, frozen-test and audit commands. Use the committed protocol, task definitions and selected policies for test reproduction. The test entry point requires a clean committed selection and matching algorithm/task fingerprints. Run `python scripts/verify_independent_cases.py --output-dir runs/independent` after reproducing the stages. It reconstructs selection from validation evidence, verifies unchanged choices against the original selection commit, audits the evaluator-only correction, checks every actual test cost/flux and recomputes task-paired bootstrap intervals. A normal Git clone with history is needed for the commit audit. All 60 tests pass; four held-out and three development CSVs replay byte for byte. Validation metrics are saved with hashes and exactly reconstruct the fixed choices; a second full validation search is optional.
