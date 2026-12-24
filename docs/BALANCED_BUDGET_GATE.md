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
python scripts/verify_balanced_budget_gate.py --output-dir runs/balanced_budget_gate
python -m unittest discover -s scripts -p "test_*.py"
```

Use the committed `configs/balanced_budget_gate_policy.json`. `--phase freeze` reconstructs it deterministically from unchanged selection IDs and validation cost columns, and leaves the old gate policy intact. This is a separate definition step. The runner evaluates all thirty original caps and preserves every unavailable result. Its comparator groups are the previous gate plus the six frozen original methods. Input, original/shared solver and output hashes, processed task IDs, environment and revision are recorded.

The verifier reconstructs the policy, rejects split/coverage changes, checks every route's own certificate and all actual costs/flux, regenerates task medians and comparisons, and reproduces the original validation risks without reselecting. It compares all new fixed routes with their original fixed controls. It also matches the previous gate's 1,800 fit/unavailable records against the unchanged, hash-checked prior artifact. For a replay, use `--output-dir runs/balanced_budget_gate_replay`, run its verifier, and compare the four numerical CSVs plus verification JSON with the committed examples. Timing and worktree metadata in manifests may differ.

## Results

Definitions and policy were committed at **`d10019c`** before the clean reported run. That run took 47.68 seconds on Windows with Python 3.14.0, NumPy 2.3.4, SciPy 1.17.1 and one OpenBLAS thread. A second run reproduces all four numerical CSVs and the verification report byte for byte. All **71 tests pass**, including four new tests for route eligibility/wire overhead, cost/balance rejection, PCG-only numerical equivalence, and public/coefficient joint setup equivalence.

| Route | Caps | Successful noisy fits | Comparison with frozen overall fixed |
| --- | ---: | ---: | --- |
| Direct | 14 | 840 | Same recorded metrics and local work; sixteen extra setup bytes |
| Classical PCG with full flux correction | 4 | 240 | Same recorded metrics and local work; sixteen extra setup bytes |
| Joint PCG | 3 | 180 | Same recorded metrics and local work; sixteen extra setup bytes |
| Adaptive | 0 | 0 | Retained as a last fallback in the implementation, unused by this committed policy |
| Unavailable | 9 | 0 | 540 records explicitly report no certified route |

The new gate covers **21 of 30 caps**, versus nineteen for the previous gate, matching the frozen fixed comparator's coverage. Both previously uncovered PCG caps are now available. At all twenty-one eligible caps, the new gate reproduces the recorded fixed metrics exactly on all sixty paired noisy datasets, has identical online costs/local products, and pays sixteen additional setup bytes. These are **1,260 successful gated fits**, not 1,260 independent physical tasks.

### Low-work accuracy and setup-inclusive costs

Each row has a cap of **1.8 million modeled local products per fit**. Errors are means across tasks of within-task five-noise median relative physical field errors. Development uses four physical tasks and validation eight. Costs are validation means for the complete declared horizon, including each route's own setup and gate. A dash means the previous gate had no certified route.

| Horizon / bytes cap per fit | New route | Development error | Validation error | Previous gate validation error | New total bytes | New total products |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 30,000 | PCG, rank 1 / target 4 | 36.4920% | 30.0008% | — | 13,864 | 1,259,660 |
| 1 / 64,000 | PCG, rank 1 / target 4 | 36.4920% | 30.0008% | 38.8070% | 13,864 | 1,259,660 |
| 1 / 160,000 | PCG, rank 1 / target 4 | 36.4920% | 30.0008% | 38.8070% | 13,864 | 1,259,660 |
| 5 / 9,384 | PCG, rank 1 / target 4 | 36.4920% | 30.0008% | — | 19,336 | 6,225,292 |
| 5 / 30,000 | Public joint PCG, rank 1 / target 4 | 19.2181% | 23.2340% | 38.4019% | 53,356 | 7,311,962.125 |
| 5 / 64,000 | Coefficient joint PCG, rank 1 / target 4 | 19.4098% | 23.1599% | 38.4019% | 173,788 | 7,401,818.125 |
| 5 / 160,000 | Coefficient joint PCG, rank 1 / target 4 | 19.4098% | 23.1599% | 38.4019% | 173,788 | 7,401,818.125 |

The matching fixed-baseline error is the new error in every row; the fixed baseline costs sixteen fewer bytes and the same local products. The apparently fractional product means come from averaging task-specific integer setup charges. For five fits, the total product allowance is nine million, rather than 1.8 million for the whole horizon.

Compared with the previous gate, the two mutually eligible one-fit PCG caps reduce validation mean error from 38.8070% to 30.0008% while lowering total bytes from 30,680 to 13,864 and products from 1,401,258.125 to 1,259,660. Each wins on six validation task medians and loses on two. The repeated cap entries use the same tasks; these are not sixteen independent physical cases.

At five fits/30,000 bytes per fit, public joint PCG reduces validation mean error from 38.4019% to 23.2340%, using 53,356 versus 72,576 bytes but **more** work: 7.312 versus 6.752 million total products. At the two coefficient-joint caps, error becomes 23.1599% with 173,788 versus 72,576 bytes and 7.402 versus 6.752 million products. These choices fit the original caps; they do not uniformly reduce cost relative to old adaptive. The three joint cap comparisons improve every validation task median.

Across the nineteen mutually eligible previous-gate caps, validation means improve at five caps and tie at fourteen. Development means improve at three, tie at fourteen and worsen at two. This difference is retained: the gate copies the earlier validation-selected policy and does not use development errors to override it. Across all twenty-one fixed-overall comparisons, both splits tie the fixed baseline at every cap. Complete comparisons with classical, joint, retained, incremental and old adaptive controls remain in the checked output.

### Higher-work controls and correctness

The direct routes are unchanged. At the original five-fit primary cap (30,000 bytes/six million products per fit), validation error remains **2.3886%**, versus 15.1397% for old adaptive and 2.3886% for fixed direct. At the larger five-fit cap (64,000 bytes/24 million products per fit), it remains **2.3734%**, versus 11.7316% and 2.3734%. Their total costs remain 46,616 bytes/27,777,772 products and 66,136 bytes/33,642,892 products, respectively.

The complete run contains 14,400 records across eight methods: **8,520 successful fits and 5,880 explicit unavailable records**, all on sixty noisy datasets from twelve physical tasks. Every successful fit meets its setup-inclusive byte/product caps and full-flux tolerance. Maximum gated flux residual is $1.13\times10^{-15}$; maximum across all successful controls is $3.27\times10^{-15}$. The original solver/task/selection files, prior gate source/configuration and prior artifacts remain unchanged. Held-out numerical cases and result files were neither run nor used.

## What this establishes and what remains

The follow-up [low-work diagnosis](LOW_WORK_DIAGNOSIS.md) now separates response-space capacity, local accuracy and noise. Its priced 96-coefficient/twelve-port source-model control reaches 2.6240% validation field error within the low-work cost forecast, while the original joint spaces have oracle floors near 22.7%. This is an explicit approximation and a proposed next gate route, not a change to the installed balanced gate or its historical results.

The low-work coverage and baseline-equivalence regression are fixed. The complete selector now returns the already validated balanced fixed route at every fixed-eligible original cap, with a sixteen-byte routing charge. It does not demonstrate a performance advantage over fixed methods or a novel adaptive allocation rule.

Low-work field errors remain **about 23–30% on validation**, despite full flux balance. Those budgets still do not provide an accurate reconstruction in these cases. The public/coefficient joint methods and classical PCG remain different approximation spaces and should not be treated as accuracy certificates merely because their flux is small. Per-task improvements are also not guaranteed, as the PCG comparison and development results show.

Future research must establish a useful gain over this strong selector, rather than rediscovering a fixed policy. Any new residual-driven allocation, finer local work increments or larger-problem solver crossover must be evaluated with all setup costs and these controls retained. Tune only on development/validation, freeze a separate protocol, and use a **fresh** held-out cohort for a later final claim. This reused validation evidence is an implementation check, not a new unbiased generalization result.

## Checked artifacts

| Artifact | Contents |
| --- | --- |
| [Configuration](../configs/balanced_budget_gate.json) and [policy](../configs/balanced_budget_gate_policy.json) | Copied candidate IDs, branch order/version, scope and route-specific conservative certificates |
| [Fit records](../examples/balanced_budget_gate_fits.csv) | All successful/unavailable records, source factor/batch counts and requested PCG work |
| [Task summaries](../examples/balanced_budget_gate_tasks.csv) | Noise medians and total costs over each horizon |
| [Comparisons](../examples/balanced_budget_gate_comparisons.csv) | Development/validation comparisons with seven controls and explicit paired coverage |
| [Gate decisions](../examples/balanced_budget_gate_decisions.csv) | Every branch, reason and own setup/fit quote |
| [Manifest](../examples/balanced_budget_gate_manifest.json) and [verification](../examples/balanced_budget_gate_verification.json) | Clean definition revision, processed IDs, support/code/input/output hashes and invariant checks |
