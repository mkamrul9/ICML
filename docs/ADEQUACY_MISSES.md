# Diagnose the six unflagged strong-stress fits

Development stress only; preserve all prior checks, threshold two and policies. Analyze all sixty noisy fits from four development parents and three paired spectral levels, including flagged controls and original-spectrum cases. These are not sixty independent physical cases.

Record the pooled standardized sensor residual, each site's score, sensor counts, true signal scale and noise-to-signal ratio. Truth-based quantities are **offline diagnostics** and cannot enter a deployed check. Compare a per-site maximum at the unchanged threshold, and a deterministic 80/20 sensor partition: refit on 80% of existing noisy observations and score only withheld readings. The partition depends only on sensor seed plus a fixed offset, not stress or truth. Compare a noise-free refit on the same locations to distinguish noise from approximation residual. Wider 144/192 source fits are offline accuracy references.

No candidate check is installed or claimed budget-eligible in this diagnostic. Refitting/withholding changes the fitted operator and must be separately priced and validated before adoption. Results, cost implications and a next-fix recommendation follow after execution.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python scripts/diagnose_adequacy_misses.py --output-dir runs/adequacy_miss
python scripts/verify_adequacy_misses.py --output-dir runs/adequacy_miss
python -m unittest discover -s scripts -p "test_*.py"
```

## Findings

Definitions were committed at `05bb073` before execution. All 85 tests pass. Two numerical CSVs and the verification report reproduce byte for byte. The auditor reproduces all sixty previous pooled scores and verifies the exact count-weighted pooling identity. Existing checks, thresholds, source models and prior artifacts remain unchanged.

| Spectrum multiplier | Original pooled flags /20 | Maximum site score flags /20 | 80/20 refit/holdout flags /20 |
| --- | ---: | ---: | ---: |
| 1× | 0 | 0 | 15 |
| 4× | 10 | 15 | 20 |
| 16× | 14 | 20 | 20 |

Five misses are all five noise realizations of development_000. Its problematic left-site score is 2.026–2.141, while the right score is 0.816–0.935. With 317 left and 256 right readings, the pooled score becomes 1.626–1.692. The remaining miss is development_003/seed301033: left score 1.009 and right score 2.887, with 276 and 161 readings, respectively. The more numerous low-residual left readings dilute the bad right-site score to 1.927.

The old statistic is exactly

$$s_{pool}^2=(n_Ls_L^2+n_Rs_R^2)/(n_L+n_R).$$

It measures overall average fit, and cannot certify that each region fits. This is the direct, demonstrated reason all six scores cross below two despite a site crossing above two. A maximum per-site statistic would have flagged every one of these six at the same threshold. This is a **development diagnostic observation**, not independent evidence of a generally optimal decision rule.

## Other contributing limits

Relative physical error and absolute noise-standardized residual are different quantities. In development_000 strong stress, true sensor RMS is 0.00434 left/0.00223 right, with noise-to-signal ratios 2.20%/6.62%. In development_003 the ratios are 6.35%/2.05%. A site's model error can be consequential relative to its field while being muted by noise scaling and subsequent cross-site averaging. These true-signal values are offline explanatory measurements and must not be used to rescale an online score.

The zero-noise refit leaves systematic residuals: development_000 has scores 1.950 left/0.376 right, and development_003 0.656 left/3.038 right, measured relative to the original configured noise scales. Thus pooling can mask an approximation error even without measurement noise, and the first parent's threshold crossing is also sensitive to noise. Removing noise does not automatically make this heuristic detect truncation.

Fitting and checking the same readings can further mask mismatch. A fixed 80/20 split and refit flags all strong cases, but also flags fifteen of twenty original-spectrum fits at threshold two. Withholding observations changes the inverse problem and fitting stability; this comparison does not prove that a held-out residual alone fixes the problem. Do not install this uncalibrated split check as a cure. Its extra refit, reduced fitting coverage and validation traffic would require a new budget analysis.

The six unflagged coarse physical errors range from 5.69% to 19.14%. Offline full 192-source/twelve-port solves give about 3.77–4.20% for the five development_000 observations and 7.35% for development_003/301033. Broader models can help, but the check's inability to spend enough at low caps remains a separate limitation. No full-field or wider-model error enters the candidate score.

## Next fix

The switch is now implemented and evaluated in the [maximum-site stage](SITE_ADEQUACY.md), with the threshold and detector price unchanged. It flags all strong-stress fits in this cohort and improves expansion outcomes, but repeated-solve costs and unaffordable expansions remain. This diagnostic's earlier artifacts and the original pooled implementation remain unchanged.

Retain the two site sums/counts already sent by the paid check and use **max(site standardized residual RMS) > 2** to flag local inadequacy. Keep the threshold, source-expansion affordability tests and explicit unaffordable status unchanged initially. Under the existing protocol this requires **no additional local prediction work or traffic**: the same two sixteen-byte replies already contain each site's squared sum and count; taking the maximum is coordinator arithmetic, excluded by the original model. Preserve separate per-site scores in the decision log instead of discarding them after summation.

This is the next implementation, not a change made in this diagnosis. Verify its numerical/cost equivalence on the same development stress cohort, compare with fixed 96/144/192 and old gates, and report any original-spectrum warnings or worse decisions. It does not solve the duplicated-solve cost or expansion affordability problem. Five borderline scores near two and only four independent parents do not establish reliable calibration; broader development/noise/site-count checks and a separately frozen fresh held-out assessment remain necessary for future performance claims.

The held-out refit is **not** the recommended immediate fix. Nor is lowering the pooled threshold after observing the misses. The evidence supports preserving regional information before adding a more expensive detector. This remains a model-adequacy heuristic, not a physical-error bound or an adaptive novelty result.

Checked artifacts: [per-fit decomposition](../examples/adequacy_miss_fits.csv), [flag summaries](../examples/adequacy_miss_summary.csv), [manifest](../examples/adequacy_miss_manifest.json) and [verification](../examples/adequacy_miss_verification.json). Reproduce into a separate output directory, run its auditor and compare the two CSVs and verification JSON. No validation/test contexts were prepared or scored, and no production policy was retuned.
