# Balanced PCG and joint fallback for low-work budgets

This extends the [direct budget gate](BUDGET_GATE.md) to the seven original low-work caps whose frozen overall fixed choice uses PCG or joint PCG. It uses only the four development and eight validation tasks, with five paired noisy fits per task. No old solver, selection, earlier artifact or held-out case is changed.

## Frozen rule and accounting

Copy the existing validation-selected overall fixed candidate at each cap. Admit its balanced direct, classical PCG/full-flux, or joint-PCG route only if **that candidate's own conservative setup and complete fit certificate**, plus the sixteen-byte gate command, fit the declared horizon. Retain the old adaptive option only as a last certified fallback. Do not search reconstruction errors or change the chosen ranks, iteration targets or priorities.

The metadata-only decision is made before any numerical context. The new command uses version two and the same eight-byte `!BBHI` layout per site, adding PCG and joint route codes. It is sent once per horizon to each of two sites. It costs sixteen setup bytes and no local arithmetic products; coordinator work remains excluded under the existing model. An unavailable decision is explicit. Mesh, source dimensions and sensor counts must remain inside the frozen certificate scope.

The classical PCG route computes the requested local diagonal-PCG response columns, sends the existing symmetric variational summary, recovers full source coefficient vectors, and applies the full weak-flux correction. It does **not** call the old parameter-sweep helper, which also computes an unused direct reference. Only the requested iterative method is executed on this route. Public or coefficient basis and stiffness setup are charged exactly as for the selected classical fixed control.

The joint route prepares its selected public/coefficient basis and the full joint trace setup, advances the fixed local source-response columns to the chosen target, and makes one final source/interface checkpoint. It uses the existing joint constrained solver with the full trace and flux constraint. It pays the joint setup, including trace-Hessian construction and the selected coefficient setup when needed; it does not borrow the direct route's setup quote. Joint fitting and classical flux repair are distinct established solver routes.

All remaining charges and exclusions are unchanged: setup, local iterations, source-space construction/factors, summary/reply/control traffic, recovery and flux correction are paid; common FEM/maps and reference evaluation and coordinator arithmetic remain outside the model. There is no factor reuse across fits, no new neural training and no claim about deployment runtime.

## Reproduction

From the GitHub folder with pinned dependencies and a normal Git checkout:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/balanced_budget_gate.py --config configs/balanced_budget_gate.json --phase run --output-dir runs/balanced_budget_gate
python -m unittest discover -s scripts -p "test_*.py"
```

Use the committed `configs/balanced_budget_gate_policy.json`. `--phase freeze` reconstructs it deterministically from unchanged selection IDs and validation cost columns, and leaves the old gate policy intact. This is a separate definition step. Definitions and policy are committed before the reported experiment. The runner evaluates all thirty original caps and preserves every unavailable result. Its comparator groups are the previous gate plus the six frozen original methods. Input, original/shared solver and output hashes, processed task IDs, environment and revision are recorded. Results and an audit command follow after the completed run.
