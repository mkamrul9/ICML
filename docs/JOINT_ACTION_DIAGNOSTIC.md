# Diagnostic of the joint controller's next action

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
