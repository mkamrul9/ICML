# Communication budgets for federated PDE reconstruction

The independent evaluation now uses four development, eight validation and twenty held-out physical cases, with five noise realizations each. At the primary setup-inclusive cap, mean physical field error is 16.21% for adaptive versus 1.94% for the validation-selected fixed Cholesky control, which wins all twenty tasks. The current adaptive advantage is not supported. See the [frozen evaluation](docs/INDEPENDENT_CASES.md).

This project studies how sites with regional measurements can reconstruct one physical field while keeping the measurements at their source. The initial question is whether a site should spend its next unit of work on a more accurate local solve or on communicating a more accurate interface update. The proposed setting is elliptic source recovery across regions with different material properties and sensor coverage.

The proposed paper title is **Flux-Constrained Inverse Learning under Communication and Computation Budgets**. The [paper scope](docs/PAPER_SCOPE.md) records the title search, intended contribution, current evidence and proposed criteria for success.

The project has reproducible numerical references for 1D and 2D inverse Poisson, fixed budget sweeps, a coefficient-informed basis with measured setup traffic, and an adaptive controller that reuses transmitted interface blocks. A local-first guard fixes premature widening. Preconditioned CG improves the harder 2D fits relative to Jacobi. Joint source and interface fitting enforces full flux balance and reduces the large error from holding sources fixed during a trace correction. Fixed joint PCG and Cholesky remain stronger controls under the tested caps. The joint stopping guard now takes affordable terminal expansions. It improves 12 of 21 feasible family/cap comparisons, ties nine, and still trails the strongest fixed control.

A separate retained-direction variant preserves earlier source spaces and restores decreasing fitted objectives during local updates. Its larger summaries increase communication cost: two feasible comparisons improve, seven tie and twelve worsen relative to the terminal-expansion controller. A fixed retained-direction control sends only its final summary; strong fixed methods remain ahead. The latest factor-row cache sends only newly appended rows and reuses local block factors. Compared with full-upload retention it improves 12 of 21 feasible comparisons, ties seven and worsens two. It beats fixed joint PCG in five comparisons, while the strongest eligible balanced fixed control remains better in all 21.

| Start here | What it answers |
| --- | --- |
| [Maximum-site paid check](docs/SITE_ADEQUACY.md) | Latest adequacy entry point, same-cost regional warning, expansion results and fixed-baseline limits |
| [Why the adequacy check misses cases](docs/ADEQUACY_MISSES.md) | Regional residual dilution, noise/holdout diagnostics and the next same-cost site-aware fix |
| [Paid source-model check](docs/COARSE_ADEQUACY.md) | Sensor-residual warnings, affordable 144/192-mode expansion, fixed-baseline comparisons and missed stress cases |
| [Omitted-mode development stress](docs/COARSE_STRESS.md) | Frozen-gate sensitivity to stronger omitted sources, paired fixed controls and approximation failure |
| [Explicit coarse-source gate](docs/COARSE_BUDGET_GATE.md) | Current version-three entry point, 96-coefficient/twelve-mode route, fixed-model controls and setup-inclusive results |
| [Low-work error diagnosis](docs/LOW_WORK_DIAGNOSIS.md) | Why three response directions and four iterations fail; priced source-coarsening controls and the next model/solver fix |
| [Balanced low-work fallbacks](docs/BALANCED_BUDGET_GATE.md) | PCG/joint routes, full setup charges, restored fixed-baseline coverage and remaining low-work errors |
| [Budget gate and direct fallback](docs/BUDGET_GATE.md) | Setup-inclusive routing, batched full-source solves, development/validation results and low-work limitations |
| [Why adaptive underperforms](docs/ADAPTIVE_GAP_DIAGNOSIS.md) | Development/validation-only capacity bounds, solve/proxy failures, cost audit and the next full-source solver fix |
| [Independent cases and held-out evaluation](docs/INDEPENDENT_CASES.md) | Frozen validation choices, twenty test tasks, paired uncertainty and the negative primary result |
| [Plain-language project guide](docs/PLAIN_LANGUAGE.md) | The practical problem, what the program does, what works, and what remains unproven |
| [Full-text joint-method review](docs/JOINT_METHOD_REVIEW.md) | Thirteen close full texts, equation-level precedents, access limits and the exact remaining hypothesis |
| [Joint action diagnostic](docs/JOINT_ACTION_DIAGNOSTIC.md) | Replay of the controller with affordable counterfactual actions, isolated stopping failures and reproducible outputs |
| [Joint stopping-guard fix](docs/JOINT_TERMINAL_EXPANSION.md) | Affordable terminal expansions, rerun fixed controls, original caps and remaining accuracy limits |
| [Retained source directions](docs/JOINT_RETAINED_DIRECTIONS.md) | Nested local updates, paid basis growth, a single-upload fixed control and the measured cost trade-off |
| [Cached factor rows](docs/JOINT_FACTOR_ROWS.md) | Versioned new-row uploads, incremental factors, full-upload equivalence and setup-inclusive fixed comparisons |
| [Literature review](docs/LITERATURE.md) | Thirty published works with methods, findings, venue verification and implications for our claim |
| [Paper scope and achievement checks](docs/PAPER_SCOPE.md) | Working title, identified problem, objectives and evidence required to establish success |
| [Equation comparison](docs/EQUATION_COMPARISON.md) | Which claims overlap prior work and why the remaining hypothesis warrants a prototype |
| [Problem and gap](docs/RESEARCH_GAP.md) | Who holds what, the proposed contribution, and which findings would rule it out |
| [Roadmap](docs/ROADMAP.md) | The sequence of work, expected outputs, decision criteria, and venue timing |
| [1D Poisson baselines](docs/POISSON_BASELINES.md) | The pooled, full-interface and local solvers for two intervals |
| [2D Poisson baselines](docs/POISSON_2D.md) | A multi-mode interface, pooled and decomposed agreement, mesh refinement, and CPU reproduction |
| [Fixed budget sweep](docs/FIXED_BUDGETS_2D.md) | How message precision, mode selection and local solve work change error |
| [Variable conductivity benchmark](docs/POISSON_2D_MODULATED.md) | A 2D test where conductivity couples interface modes, with pooled verification and matched budgets |
| [Coefficient-informed basis](docs/COEFFICIENT_PORTS_2D.md) | A fixed basis derived from regional PDEs, compared before and after charging setup |
| [Adaptive budget experiment](docs/ADAPTIVE_2D.md) | The controller, decision log, setup accounting and comparison with the fixed controls |
| [Adaptive interface reuse](docs/ADAPTIVE_INTERFACE_REUSE.md) | Incremental uploads, numerical equivalence checks and results under the original caps |
| [Harder 2D benchmark](docs/POISSON_2D_HARD.md) | A larger inverse block, CPU solve timing and equal-budget comparisons including setup |
| [Local-first widening guard](docs/ADAPTIVE_LOCAL_FIRST.md) | The corrected fallback, hard-case regression checks and matched fixed controls |
| [Preconditioned CG comparison](docs/ADAPTIVE_PCG_2D.md) | Symmetric interface updates, adaptive reuse, and fixed Jacobi, CG and direct controls |
| [PCG flux balance](docs/CONSERVATIVE_PCG_2D.md) | Full and projected flux correction with matched setup, field error and flux comparisons |
| [Joint source and interface fit](docs/JOINT_PCG_2D.md) | Constrained source updates, full flux balance, original budget comparisons and CPU reproduction |
| [Data protocol](docs/DATA_PROTOCOL.md) | Generated sensor measurements, reference solutions and the plan for later training data |
| [Step log](docs/STEP_LOG.md) | What we did at each step, how, why, and the result |
| [Reproduction guide](docs/REPRODUCIBILITY.md) | How to run the references and diagnostic, interpret outputs, and log later experiments |

## Run the references

From this directory, run the diagnostic and the 1D reference with Python 3.11 or later. These two runs use only the standard library.

```sh
python scripts/interface_diagnostic.py --config configs/interface_diagnostic.json --output runs/interface_diagnostic.csv
python scripts/poisson_1d.py --config configs/poisson_1d.json --output runs/poisson_1d.csv
```

The [2D guide](docs/POISSON_2D.md) shows how to install the pinned CPU dependencies and run the 2D experiment. The [reproduction guide](docs/REPRODUCIBILITY.md) links to each sweep, the test command and the checked outputs.

## Collaborating

The contents of this directory are the intended GitHub repository. Use this directory as the repository root. The parent project directory's `local/` folder is available for scratch files and private materials. The repository ignore rules cover transient run output, environments, model weights and common secret files. Review the staged file list when adding new material.

Add each research decision to [the roadmap](docs/ROADMAP.md) or the relevant protocol with the evidence that led to it. Commit experiment definitions before running the final evaluation, archive the corresponding run manifests, and record the commit and configuration for each reported result. Establish ownership and a license with the authors before public release, and follow the venue's instructions for anonymized supplementary material if submitting.

For the first GitHub upload, create an empty repository in the team's chosen account or organization. From this directory, connect it and push the local `main` branch:

```sh
git remote add origin https://github.com/YOUR-ORG/YOUR-REPOSITORY.git
git push -u origin main
```
