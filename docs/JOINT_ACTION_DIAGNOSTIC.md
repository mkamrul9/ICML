# Diagnostic of the joint controller's next action

The subsequent [terminal-expansion experiment](JOINT_TERMINAL_EXPANSION.md) implements the identified stopping change, reruns the original budgets and fixed controls, and records both helpful and worsening individual expansions. The historical diagnostic below remains reproducible.

This development experiment tests a specific hypothesis before changing the controller: at a visited checkpoint, do its local-work and next-direction scores rank the actual improvements from the two affordable next actions? It can distinguish poor rankings from an ineffective action set. It does not introduce a new online method or establish novelty.

## Frozen experiment definition

The [diagnostic configuration](../configs/poisson_2d_joint_action_diagnostic.json) references the original hard case, caps, action levels, families, five noise seeds and saved joint outputs. No source, material, sensor, budget or controller setting is changed. The physical problem remains one synthetic task. Some checkpoints recur across caps; counts are descriptive and are not independent statistical observations.

At each visited checkpoint, run the original chooser before inspecting counterfactual answers. Copy mutable PCG state separately for each branch, retain immutable physical maps, and try the next local-iteration level or the next source-response direction level. Count the original probe and each prospective action under the original online cap after setup. Skip actions unaffordable after the probe. Continue the actual trajectory with the original chosen action and verify that its answer matches the corresponding independent branch.

Record changes in field error to pooled and physical truth, inverse objective, source error, full source stationarity and full flux. Rank both raw field-error gains and gains divided by the predicted fraction of remaining byte plus work budgets. The denominator is the same two-budget normalization used by the chooser. It is a diagnostic convention, not a universal utility measure. A positive gain means the action improved the relevant field error. A distinct positive best gain must exceed the configured tolerance, $10^{-12}$. Ties and cases without a positive gain are reported separately. One-action and two-action decisions are separated.

The complete ordered final-fit and decision records must exactly reproduce both existing CSVs at their saved 12-digit precision. This guards against accidentally changing the policy during diagnosis. Final cap and reduced KKT checks remain in force on every branch.

Reference solutions are used only by this offline diagnostic. Extra branch calculations, reference access and evaluation work are diagnostic overhead outside the simulated online controller; they must not be credited as deployable performance or treated as free additional policy steps. The output records prospective costs for individual branches, not the total cost of running the offline investigation.

## Reproduce

From the repository root, with the [pinned CPU environment](../requirements-poisson-2d.txt):

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_joint_actions.py --config configs/poisson_2d_joint_action_diagnostic.json --output-dir runs/joint_actions
python -m unittest discover -s scripts -p "test_poisson_2d_joint*.py"
~~~

On Linux/macOS use `export OPENBLAS_NUM_THREADS=1`. Outputs are `poisson_2d_joint_actions_checkpoints.csv`, `poisson_2d_joint_actions_branches.csv`, `poisson_2d_joint_actions_summary.csv` and a JSON manifest recording code revision, dirty state, input/output hashes, versions and elapsed diagnostic time. The code must be committed before the recorded evaluation. Report code/environment changes if CSV replay fails.

## Interpretation rules

If many distinct positive alternatives are missed, investigate the score and guard. If neither branch helps, investigate the available source spaces or local solve progression. If a one-step reference-aware choice helps but the final fixed controls remain stronger, one-step selection alone has not solved the allocation problem. The main fixed-baseline comparison remains [the unchanged joint benchmark](JOINT_PCG_2D.md). Any new rule requires a separate validation and held-out task experiment.

## Checked development results

The frozen code at `e5bda64` ran from a clean working tree on Python 3.14.0, NumPy 2.3.4 and SciPy 1.17.1 with one OpenBLAS thread. The diagnostic took about 3.45 seconds on this machine, excluding environment installation. It exactly replayed all 105 original final-fit rows and 375 original decision rows. It evaluated 270 visited checkpoints and 385 counterfactual branches. Forty-five checkpoints had no affordable action, 65 had one, and 160 had two.

| Family | Checkpoints with two affordable actions | Chose distinct best positive gain | Missed a helpful available action across all checkpoints |
| --- | ---: | ---: | ---: |
| Public sine | 110 | 110 | 45 |
| Coefficient-informed | 50 | 50 | 15 |

These counts are the same whether scoring raw field gains or gain per remaining-budget fraction, and whether evaluating against pooled or physical reference. They describe this development task only. The 160 two-action decisions include repeated checkpoints under different caps; they comprise 30 distinct `(family, noise seed, rank, local steps)` combinations. They do not provide 160 independent samples or evidence of generalization.

The 60 missed positive actions were stops: 35 used `local_needed_unaffordable`, and 25 used `widening_unverified`. In all 60, a direction expansion still fitted the original remaining caps and improved field error in the diagnostic. A large local proxy could prevent expansion after the next local level became too expensive; the probe requirement could also prevent the last available expansion. This isolates a stopping limitation of the current guard in the joint solver. It does not prove that the same fallback is appropriate for the earlier approximate, nonconservative solver.

All 220 direction-expansion branches improved both measured field errors. Of 165 local-iteration branches, 130 improved them and 35 worsened them. Five of the worsening local branches were actually selected when the alternative direction action was unavailable. The other 30 were correctly rejected in favor of direction expansion. All 35 worsening local branches also increased the reduced inverse objective. PCG responses at a later iteration need not span the earlier response space, so local progression is not nested optimization and has no monotonic-objective guarantee.

The maximum full flux residual across all 385 branches was $6.96\times10^{-16}$. Every branch passed its trace/projected-source stationarity check and remained inside the original prospective cap. Mutable-cache isolation and equality with independently evaluated selected branches also passed. All 42 repository tests passed, including seven targeted joint tests and two new diagnostic tests. An independent second run reproduced all three diagnostic CSV files byte for byte.

| Checked artifact | Contents |
| --- | --- |
| [Checkpoints](../examples/poisson_2d_joint_actions_checkpoints.csv) | Scores, original choices, available branches, before metrics and ranking categories |
| [Branches](../examples/poisson_2d_joint_actions_branches.csv) | Prospective costs, before/after errors, gains, source errors, stationarity and flux |
| [Summary](../examples/poisson_2d_joint_actions_summary.csv) | Descriptive counts by family, raw/cost-normalized metric and one/two-action scope |
| [Manifest](../examples/poisson_2d_joint_actions_manifest.json) | Source revision, clean state, command, versions and checksums |

No online policy has changed in this experiment; the stronger fixed-baseline results therefore remain unchanged. The next bounded experiment should address terminal stopping in the joint method, while charging all new checkpoints. At a fixed local-iteration level, adding response columns retains the previous columns and gives a nested source space, so a joint refit cannot worsen its exact constrained objective. This standard property motivates testing a terminal expansion when local work or probing is unaffordable. It gives no guarantee of improved physical field error. Changes to local progression should separately consider retaining old response directions and the additional basis/packet costs. Do not combine both changes before attributing their effects.
