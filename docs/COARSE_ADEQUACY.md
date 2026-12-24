# Paid source-model adequacy check

Development stress only, with the prior gate and all existing controls unchanged. Definitions are committed before the run. The threshold is fixed at standardized sensor residual RMS > 2; no truth field, stress multiplier or reconstruction error enters the online rule. Each site computes prediction residuals using the retained 96 source columns and full trace at its existing fitting sensors, divides by its declared positive measurement-noise standard deviation, and reports squared residual sum and count.

The check pays two eight-byte requests plus two sixteen-byte replies (48 bytes per fit), and n*(96+q+3) modeled products across sites for prediction, standardization and squares. This is a heuristic lack-of-fit score, not a calibrated statistical test: fitting reduces residuals and discretization can increase them. Noise scales are assumed known as in this simulator.

Reserve the coarse solve **and check** before admission. After a score above two, choose the widest affordable 144- or 192-coefficient source model at twelve ports. Pay the complete coarse solve already performed, check, an additional sixteen-byte source-choice command, complete wider solve and flux repair. Public stiffness setup is shared and paid once. If no expansion fits, return the coarse answer with an explicit needs-expansion/unaffordable flag. Do not promise a quality guarantee for that output. The original sixteen-byte initial gate command remains paid. No inter-fit factor reuse or free trial solve is used.

Compare all thirty original caps against the previous gate, fixed 96/144/192-source direct routes and six original frozen comparator groups. Fixed routes pay their own setup/solve costs and no adaptive check. Stress uses the same four development parents, three norm-preserving spectral multipliers and five paired noise seeds. Twelve variants are not twelve independent parents. No validation/test cases or tuning are used.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/coarse_adequacy.py --output-dir runs/coarse_adequacy
python scripts/verify_coarse_adequacy.py --output-dir runs/coarse_adequacy
python -m unittest discover -s scripts -p "test_*.py"
```

Common FEM/system formation, memory operations, reference metrics and coordinator arithmetic retain the original exclusions. The decision function uses local sensor data and configured noise scales; physical references are accessed only for offline metrics after execution. Initial definitions were committed at `e768466`; `bdbf68b` moves admission before paid context construction. The final run uses that corrected execution order. Earlier numerical executions give byte-identical four CSVs, so the correction changes neither selected actions nor reported numerical outcomes.

## Results: useful warnings, incomplete detection, no fixed-baseline advantage

All 84 tests pass. The auditor checks hashes, development-only scope, all setup-inclusive caps and flux, summary recomputation, and exact check/expansion work and bytes against the corresponding fixed routes. It verifies every checked answer equals the chosen fixed source model's answer, with all repeated work paid. Four numerical CSVs reproduce byte for byte across executions. No threshold or policy was tuned after seeing stress results.

At each representative cap, the check flags **0/20** original-spectrum noisy fits, **10/20** at 4× omitted-mode stress and **14/20** at 16×. Six strong-stress fits remain unflagged; their physical errors range from **5.69% to 19.14%** at the larger representative cap. The `adequate` status is therefore not a physical-accuracy certificate. These twenty repeats are five paired noises from four development parents, not twenty independent physical cases. The fitting residual can remain small while an omitted source model gives an inaccurate physical field.

| Stress factor | Checked field error, 1.8m products/fit | Checked, 6m products/fit | Checked, 24m products/fit | Fixed 96 | Fixed 144 | Fixed 192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1× | 0.9888% | 0.9888% | 0.9888% | 0.9888% | 1.1191% | 1.1873% |
| 4× | 3.4582% | 3.1313% | 2.4477% | 3.4582% | 2.8802% | 1.9382% |
| 16× | 13.3064% | 11.2502% | 6.6407% | 13.3064% | 10.5890% | 6.1393% |

The low-work column uses one fit/30,000 bytes. The other columns use five fits/30,000 bytes/six million products per fit and five fits/64,000 bytes/24 million products per fit. All errors are means across the four parent-level five-noise median physical errors. Fixed 144/192 errors are shown for their eligible larger budgets only: **neither fits the 1.8m cap**, and fixed 192 need not fit every byte cap. Complete eligibility and all eleven method comparisons at thirty original caps remain in the saved tables.

At 1.8m, every flagged case is returned as coarse with `needs_expansion_unaffordable`; the check cannot make missing work available. At the 6m representative cap, flagged fits expand to 144 coefficients, because paying the coarse solve plus check plus a new 192 solve exceeds the remaining product budget. At 24m they can expand to 192. Six unflagged strong-stress fits remain coarse even there, which explains part of the gap to fixed full-source solving.

The check is not uniformly better than fixed policies. It improves stressed coarse-model means when expansion fits, but at 4×/16× both fixed 144 and fixed 192 can give lower errors at eligible caps without the preliminary coarse calculation and check. The old higher-budget gate also remains competitive: at the 24m example its 16× mean is 6.0950%, versus checked 6.6407%, using its frozen sixteen-port full-source route. Original-spectrum checked fits retain the simpler model and avoid unnecessary expansion in this cohort; this does not prove a universally optimal threshold.

## Paid overhead and limits

For no expansion, mean total checked cost is **19,368 bytes/1,713,002.5 products** for one fit and **46,856 bytes/8,492,004.5 products** for five. Fractional work values are averages over four parents with different reading counts; individual costs are integers. Fixed96 costs 19,304 bytes/1,641,484 products for one fit or 46,600 bytes/8,134,412 for five. Differences include the initial sixteen-byte routing command and the paid per-fit residual check.

At 16× stress, five-fit checked means are 70,796 bytes/19,484,076.5 products at the 6m cap, and 70,796 bytes/27,923,668.5 products at the 24m cap. They include both solves for expanded fits. Fixed144 costs 46,600 bytes/15,721,212 products and fixed192 46,600 bytes/27,777,772 products over five fits. The checked route spends budget discovering the model choice; it cannot claim these extra solves or diagnostic traffic are free.

At the tight five-fit 9,384-byte cap, the coarse-plus-check route uses 46,856 of 46,920 total bytes before expansion. Even with a large product allowance there is insufficient traffic for a second complete solve. A fixed wider solve can fit a cap where this sequential trial-and-expand scheme cannot. This is a controller limitation, recorded as unaffordable expansion rather than an execution failure or a guarantee that no solver fits.

There are 19,800 method/cap/noise records, 1,260 admitted checked decisions and eleven methods. Across decisions, 756 retain the model as adequate, 216 flag a need that cannot be afforded, and 288 expand. These are repeated analyses of four parents and twelve paired spectral variants. Every successful fit satisfies its caps and full flux; validation and test contexts remain excluded. Earlier gate code, policies and historical artifacts are unchanged.

## Next research gate

The paid check is implemented as a separate experimental entry point and its limitations are explicit. It is a warning heuristic, not a model-accuracy certificate or a replacement for the previous gate's known fixed choices. Before using it for a final policy, study an independently checked residual or an omitted-mode gain estimate with its own price, and reduce duplicated solve/message costs through explicitly accounted reuse. Do not merely tune the threshold to the stress labels. Retain fixed 96/144/192 and original controls; freeze any improved design separately before a fresh held-out cohort.

Checked artifacts use `examples/coarse_adequacy_`: [fits](../examples/coarse_adequacy_fits.csv), [task medians](../examples/coarse_adequacy_tasks.csv), [all-cap summaries](../examples/coarse_adequacy_summary.csv), [scores/actions](../examples/coarse_adequacy_decisions.csv), [manifest](../examples/coarse_adequacy_manifest.json) and [verification](../examples/coarse_adequacy_verification.json). Reproduce into a separate output directory and run its verifier. The model choices access local observations/noise scales; reference fields and stress labels remain offline evaluation inputs.
