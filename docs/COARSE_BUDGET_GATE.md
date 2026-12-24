# Explicit 96-coefficient, twelve-interface-mode gate route

This implements the source-model route identified in the [low-work diagnosis](LOW_WORK_DIAGNOSIS.md). The new gate is version three and has its own configuration/policy/source. Existing solvers, gate versions, frozen selections and earlier artifacts remain reproducible and unchanged. Only the four development and eight validation tasks are evaluated; held-out cases are excluded before numerical preparation.

## Model and routing contract

The new route retains x-source modes 0–7 and y-source modes 1–12, **96 coefficients per region**, from the original 192-coordinate source space. It solves that restricted inverse by a batched Cholesky calculation with **twelve public sine interface modes**, then applies the complete weak-flux correction. Omitted source coefficients are explicitly zero in the full 192-coordinate output. This is an approximation/model choice, not an exact solve of the original full-source inverse.

The gate keeps the frozen full-source direct choice where its complete certificate fits. Otherwise it tries the explicit coarse-source route before the older PCG/joint/adaptive options, each with its own certificate. A cap with no certified route remains explicit. Decisions use only the committed catalog and cost metadata, never truth, pooled fits, error measurements or a source-selection oracle. The supported source-mode ordering, mesh, source count and sensor range are checked.

Each site receives an eight-byte `!BBHI` command once per horizon: version three, route code, port rank and catalog ordinal. The ordinal identifies the pre-agreed source cutoff. Two sites cost **sixteen setup bytes** and no local diagnostic products, as in earlier gates. The chosen coarse route prepares only its public basis/stiffness and restricted matrices: no coefficient SVD, adaptive family, full-source Cholesky or joint setup is executed on this path.

Each fit makes one **96-by-96** local factorization and one solve with 25 right-hand sides per region. All source-factor, projection, substitution, condensation, recovery, summary/reply and full-flux costs use the actual reduced dimension. Public stiffness setup and the model-choice command remain paid. Common FEM/maps/local-system formation, reference evaluation, coordinator arithmetic and memory gather/embedding remain excluded under the original model. Local factors are paid per fit, with no reuse across noise repetitions. This is not an end-to-end runtime model.

## Comparators and correctness

Evaluate all thirty original caps on the sixty existing development/validation noisy datasets. Controls include the previous balanced gate, a **fixed identical 96-coefficient/twelve-mode solve without the gate's sixteen-byte charge**, and the six original frozen comparator groups. The old fixed registry did not include source truncation; report gains over those methods separately from the identical fixed coarse control.

Also rerun the nine predefined fixed coarse source/port candidates as task-level controls. These do not change the predeclared gate choice or search for a per-task winner. The 96/twelve-mode choice was identified using prior development/validation evidence; current validation is reused implementation evidence, not a new unbiased generalization result.

For each dataset, independently fit the **restricted** global response matrix to the original measurements and compare a complete-interface restricted regional solve against it. This checks correctness of restriction, coefficient embedding and full flux. Original-source truth and original pooled metrics remain the accuracy endpoints in the main comparisons; agreement with the restricted pooled model must not be called original-model pooled equivalence. References and candidate-grid runs are offline benchmark work, not inputs to the execution gate.

## Reproduction

From the GitHub folder with pinned dependencies:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/coarse_budget_gate.py --config configs/coarse_budget_gate.json --phase run --output-dir runs/coarse_budget_gate
python scripts/verify_coarse_budget_gate.py --output-dir runs/coarse_budget_gate
python -m unittest discover -s scripts -p "test_*.py"
```

Use the committed `configs/coarse_budget_gate_policy.json`; `--phase freeze` deterministically reconstructs it from frozen original IDs/costs and the explicit model configuration, leaving prior policies unchanged. Definitions were committed as **`27fd7c4`** before the clean reported run. Outputs contain all fits, task medians, eight paired comparator groups, gate certificates, fixed-grid fits/summaries, restricted pooled references and a manifest with code/support/input/output hashes, processed task IDs and environment.

The auditor reconstructs the policy, checks exact split/fit coverage and every actual/quoted cap, recomputes summaries/comparisons, and reproduces the six original frozen validation risks. It checks all 1,800 previous-gate records against their saved artifact and all 540 fixed coarse controls against the prior diagnosis. It also verifies restricted pooled equivalence, model dimensions, omitted-source metadata and factor/batch counts. To replay, run into `runs/coarse_budget_gate_replay`, audit it, and compare its seven numerical CSVs plus verification JSON with the committed examples. Manifests preserve timing and worktree status, so are excluded from byte comparisons.

## Results

The clean run took **37.76 seconds** in the recorded Windows/Python 3.14.0/NumPy 2.3.4/SciPy 1.17.1 environment with one OpenBLAS thread. All **80 tests pass**, including five new policy/command, overhead/scope, minimal-execution, prototype-equivalence and independent restricted-reference tests. Seven CSVs and the verification report reproduce byte for byte in a second run.

| Selected route | Caps | Successful gated fits | Source coefficients per site |
| --- | ---: | ---: | ---: |
| Original full-source direct | 14 | 840 | 192 |
| Explicit coarse-source direct | 7 | 420 | 96 retained, 96 omitted |
| Unavailable | 9 | 0 | No solver executed; 540 explicit unavailable records |

Coverage remains twenty-one of thirty caps. The new coarse route replaces the previous four PCG and three joint low-work routes; all fourteen higher-work full-source choices are unchanged. The metadata rule is fixed before execution and makes no per-case accuracy decision.

### Low-work performance at the same complete budgets

Every row below permits **1.8 million local products per fit**. Errors are means of task-level five-noise median relative physical field errors, evaluated against the original full-source fine truth. There are four development and eight validation physical tasks. Combined byte-cap entries repeat the same fixed policy and do not add independent evidence.

| Horizon / bytes cap per fit | Previous route | Development: previous → new | Validation: previous → new |
| --- | --- | ---: | ---: |
| 1 / 30,000, 64,000 or 160,000 | Classical PCG/full flux | 36.4920% → **0.9888%** | 30.0008% → **2.6240%** |
| 5 / 9,384 | Classical PCG/full flux | 36.4920% → **0.9888%** | 30.0008% → **2.6240%** |
| 5 / 30,000 | Public joint PCG | 19.2181% → **0.9888%** | 23.2340% → **2.6240%** |
| 5 / 64,000 or 160,000 | Coefficient joint PCG | 19.4098% → **0.9888%** | 23.1599% → **2.6240%** |

At each of these seven caps, all four development and all eight validation task medians improve against the previous gate and original frozen overall fixed comparator. The gain is the explicit source-model/solver choice. The **identical fixed coarse baseline ties the gate on every fit** at these caps and costs sixteen fewer setup bytes; this does not demonstrate an adaptive allocation advantage.

| Charged cost | Coarse gate bytes | Coarse gate local products |
| --- | ---: | ---: |
| Stiffness setup and model-choice command | 12,496 | 18,252 |
| Each fit, including complete flux repair | 6,824 | 1,623,232 |
| One-fit total | **19,320** | **1,641,484** |
| Five-fit total | **46,616** | **8,134,412** |

The tightest five-fit case allows 46,920 bytes and nine million products, so both caps hold, including setup. No factor is amortized across fits. The fixed coarse solver uses 19,304 bytes for one fit or 46,600 for five, with the same products.

This is an accuracy improvement within the cap, not uniform cost reduction versus old low-work methods. One-fit PCG previously used 13,864 bytes/1.260m products. Five-fit PCG used 19,336 bytes/6.225m products. Public joint used 53,356 bytes/7.312m products; coefficient joint used 173,788 bytes/7.402m products. Coarse solving spends more work than each of these, but remains below the declared allowance; its communication can be higher or lower depending on the comparator.

### Higher-work and fixed-model comparisons

At the five-fit primary cap (30,000 bytes/six million products per fit), the full-source gate remains at **2.3886% validation error**, with 46,616 total bytes and 27,777,772 products. At five fits/64,000 bytes/24 million products per fit, it remains at **2.3734%**, with 66,136 bytes and 33,642,892 products. Both reproduce the corresponding frozen fixed direct result plus sixteen setup bytes.

Against the previous balanced gate, development and validation mean errors improve at seven caps and tie at fourteen, covering all twenty-one mutually eligible caps. Against the fixed coarse model, validation means tie at the seven low-work caps and are lower at fourteen higher-work caps. **Development means are higher at those fourteen caps** than the fixed coarse model's 0.9888%. That difference is retained; the gate does not inspect development truth to switch its higher-work route.

The nine predefined coarse candidates were reproduced without changing ranks/cutoffs after execution. The 96/twelve-mode control has the lowest validation mean field error in this small predefined grid. It still leaves model bias: its mean relative source-coefficient error is **0.6527** on validation, its error to the original pooled field is **2.9756%**, and its reserved-sensor relative RMSE is **2.5520%**. Report these alongside temperature-field accuracy; omitted fine source details have not been recovered. The prior zero-noise diagnosis also documented truncation bias, and this stage does not add a new stress cohort with stronger omitted-frequency sources.

## Correctness and interpretation

Across all sixty original noisy datasets, complete-interface restricted solves agree with independently pooled restricted fits within **$2.48\times10^{-13}$ relative field error** and $5.23\times10^{-12}$ relative coefficient difference. This is agreement within the **96-coefficient model**. The installed twelve-mode/flux-corrected route differs from that restricted pooled reference by at most **0.3176%**, and intentionally does not reproduce the original 192-coefficient pooled solution.

All **9,900 successful records** across nine methods satisfy their setup-inclusive caps and full-flux tolerance; 6,300 unavailable records remain explicit. Maximum gated flux residual is $2.59\times10^{-16}$, and maximum over all successful controls is $3.27\times10^{-15}$. There are 16,200 method/cap/noise records, but only sixty noisy datasets from twelve independent physical tasks. Reference and candidate-grid work is offline benchmark overhead and is not hidden in the cheap route's execution.

The concrete next fix is implemented and its numerical/cost forecast reproduced. It introduces a useful fixed approximation baseline; it does not establish a novel controller, exact full-source identification, independent generalization or publication readiness. Model selection was informed by the earlier development/validation diagnosis, and the same validation tasks are reused here for implementation checks. Keep source-spectrum stress tests and any new final held-out evaluation as separately defined future experiments. Prior gates, selections, artifacts and held-out cases remain unchanged.

## Checked artifacts

| Artifact | Contents |
| --- | --- |
| [Configuration](../configs/coarse_budget_gate.json) and [version-three policy](../configs/coarse_budget_gate_policy.json) | Explicit model/catalog, ordering checks, branch order and conservative route certificates |
| [Fits](../examples/coarse_budget_gate_fits.csv) and [task summaries](../examples/coarse_budget_gate_tasks.csv) | All successful/unavailable rows, original-truth metrics, retained/omitted source counts and total costs |
| [Comparisons](../examples/coarse_budget_gate_comparisons.csv) | Previous gate, identical fixed coarse solver and six frozen comparator groups |
| [Decisions](../examples/coarse_budget_gate_decisions.csv) | Metadata-only branch reasons and setup/fit quotes |
| [Fixed candidates](../examples/coarse_budget_gate_fixed_candidates.csv) and [summaries](../examples/coarse_budget_gate_fixed_summary.csv) | Nine predefined model/port combinations, reproduced from the diagnosis |
| [Restricted references](../examples/coarse_budget_gate_references.csv) | Full-interface/pooled checks within the restricted model and twelve-mode approximation distances |
| [Manifest](../examples/coarse_budget_gate_manifest.json) and [verification](../examples/coarse_budget_gate_verification.json) | Clean definition revision, exact task IDs, all hashes and coverage/cost/reference audit |
