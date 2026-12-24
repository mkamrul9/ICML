# Maximum per-site adequacy check

This switches the experimental paid check to the maximum site standardized residual RMS at the **unchanged threshold of two**, preserving the old pooled check as a separate comparator. No other policy, source-model choice or affordability rule changes. All four development stress parents, three paired spectrum levels and five noise seeds are reused; validation and test contexts are forbidden.

Each site's squared residual sum and count already travel in its sixteen-byte reply. Keeping the site scores instead of immediately pooling adds coordinator arithmetic only, excluded under the existing model. Local prediction work and the two-site check's 48 bytes per fit are identical. Log both site scores and the old pooled score. Coarse solve, initial command, check, any expansion command, full wider solve and flux repair remain paid; no inter-fit factor reuse is introduced. An identified need without enough remaining bytes or products still returns `needs_expansion_unaffordable`.

Compare all thirty original caps against the old pooled check, previous coarse gate, fixed 96/144/192-source solvers and six original frozen comparator groups. The source-model and detector are separate issues; better detection does not make an expansion affordable or guarantee lower physical error.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python scripts/site_adequacy.py --output-dir runs/site_adequacy
python scripts/verify_site_adequacy.py --output-dir runs/site_adequacy
python -m unittest discover -s scripts -p "test_*.py"
```

Definitions were committed at `4abb186` before running. No threshold retuning or per-case truth-based choice is permitted. The earlier check and archived results remain unchanged. The auditor reconstructs every check/expansion cost and verifies every answer against the selected fixed model, rechecks all caps/flux, recomputes summary errors, and matches all 19,800 old controller/control records against their unchanged saved artifact. Source/support/input/output hashes and development parent IDs are recorded. Reproduce into a separate directory and compare its four numerical CSVs and verification JSON after auditing.

## Results

All **87 tests pass**, including maximum-versus-pooled behavior at identical modeled price and admission before setup. Four numerical CSVs and verification JSON reproduce byte for byte. All sixty noisy stress datasets come from four development parents with three paired spectral levels and five noises; they are not sixty independent physical cases. No validation/test contexts or new policy tuning are used.

At a representative admitted cap, the original/4×/16× flag counts are **0/20, 15/20 and 20/20**, compared with pooled **0/20, 10/20 and 14/20**. All six previously unflagged strong-stress fits are now flagged at the unchanged threshold. This demonstrates the regional-dilution correction on this cohort, not reliable calibration for arbitrary sites, spectra or noise levels.

Errors below are means of the four parent-level five-noise median relative physical field errors. Medium budget means five fits/30,000 bytes/six million products per fit; high means five fits/64,000 bytes/24 million products per fit. All costs include setup and repeated work.

| Stress | Pooled check, medium | Maximum-site, medium | Fixed144, medium | Pooled check, high | Maximum-site, high | Fixed192, high |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1× | 0.9888% | 0.9888% | 1.1191% | 0.9888% | 0.9888% | 1.1873% |
| 4× | 3.1313% | **2.9538%** | 2.8802% | 2.4477% | **2.0279%** | 1.9382% |
| 16× | 11.2502% | **10.5890%** | 10.5890% | 6.6407% | **6.1393%** | 6.1393% |

At strong stress, all twenty fits expand to 144 coefficients at the medium cap and 192 at the high cap, yielding the same answers as those fixed source models. Moderate stress leaves five fits coarse, and fixed wider models can still be more accurate. The old coarse gate also remains in the comparisons, including its sixteen-port full-source choices at larger caps; no claim that the new check dominates every frozen comparator is made.

At the 1.8m-product one-fit/30,000-byte cap, strong-stress error remains **13.3064%** and moderate remains **3.4582%**. The model need is now flagged more often but expansion is unaffordable. At the tight five-fit 9,384-byte cap, traffic can prevent expansion even when arithmetic allowance is larger. Flagging does not create budget or certify the returned coarse answer.

## Same check cost, larger conditional execution cost

The per-fit check still costs exactly **48 bytes** and the same n*(96+q+3) local products. No new sensor readings, local fits or source-response columns are needed to calculate the maximum. Logged site scores come from the two site sums/counts already in the protocol. Coordinator arithmetic and memory/logging remain excluded under the established model.

At 16× stress over five fits, the medium-cap maximum-site method now costs **81,056 bytes/24,194,964.5 products**, versus pooled **70,796 bytes/19,484,076.5 products**. At the high cap it costs **81,056 bytes/36,251,524.5 products**, versus pooled **70,796 bytes/27,923,668.5 products**. Fractional work values are means across parents with different reading counts. More fits now expand, so whole-method cost rises even though the detector price does not.

Fixed144 costs 46,600 bytes/15,721,212 products for five fits and fixed192 costs 46,600 bytes/27,777,772 products. The strong-stress maximum-site method ties their corresponding field errors while spending more, because it already paid for a coarse solve and a check. At the medium cap fixed192 itself is eligible and more accurate than the checked 144 route, but paying both coarse and full-source solves would exceed the checked route's remaining allowance. This is the existing sequential-allocation limitation, not a numerical failure.

Across 1,260 admitted decisions, 525 retain the coarse model, 315 report unaffordable need, and 420 expand. The pooled counts were 756, 216 and 288. All **12,840 successful fits** among 21,600 records across twelve methods meet both setup-inclusive caps and full-flux tolerance. Maximum successful flux is below 1.24e-15. Unavailable records and the full thirty-cap comparisons remain explicit.

## Interpretation and next work

The requested aggregation switch is implemented in `scripts/site_adequacy.py`, the latest experimental adequacy entry point. Threshold, source models and budget accounting are unchanged; the previous pooled script/configuration/results remain reproducible. The stronger site-aware warning fixes the six observed misses and improves stressed accuracy where expansion fits, but is not an accuracy certificate or a demonstrated advantage over an appropriately fixed wider solve.

Next study paid reuse or planning that avoids duplicated coarse/wider solve and message costs, while retaining fixed 96/144/192 and all original controls. Broader development calibration remains needed before freezing a final policy for a fresh held-out cohort. Recovery of omitted source details and publication novelty are not established by this detector change.

Checked files: [fits](../examples/site_adequacy_fits.csv), [task medians](../examples/site_adequacy_tasks.csv), [all-cap summaries](../examples/site_adequacy_summary.csv), [site scores/actions](../examples/site_adequacy_decisions.csv), [manifest](../examples/site_adequacy_manifest.json) and [verification](../examples/site_adequacy_verification.json). Existing production/source files, prior artifacts and validation/test numerical cases are unchanged.
