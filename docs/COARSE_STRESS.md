# Development stress: stronger omitted source modes

Freeze the version-three gate and all previous comparator choices. For each of the four existing development parents, amplify source x modes 8–15 by factors 1, 4 and 16, then normalize each site's entire source coefficient vector back to its original L2 norm. This changes spectral allocation rather than total source strength. Recompute the fine-grid truth and observations; preserve material, mesh, sensor placement, absolute noise, ridge and five paired noise seeds. These twelve variants are paired shifts of **four parents**, not twelve independent physical tasks. Validation and test contexts are forbidden.

The comparison includes all thirty original caps, full setup and model commands, the previous balanced gate, identical fixed coarse solver and six original fixed/adaptive controls. The fixed full-source choices remain frozen, so this tests transfer of existing policies without stress-based retuning. Stronger omitted modes can change field scale and hence relative measurement SNR despite fixed coefficient norm; this is recorded as part of the stress scope. Restricted-model pooled checks verify numerical correctness without claiming the reduced model can represent the stressed truth.

Run with pinned dependencies from the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/coarse_stress.py --output-dir runs/coarse_stress
python scripts/verify_coarse_stress.py --output-dir runs/coarse_stress
python -m unittest discover -s scripts -p "test_*.py"
```

Definitions were committed at `579d43c` before execution. Earlier scripts, policies and artifacts are preserved. No stress result enters gate decisions. All 82 tests pass, including norm/ratio checks and rejection of validation/test stress contexts. A second execution reproduces all five numerical CSVs and verification JSON byte for byte; manifests retain timing/worktree differences.

## Results

Errors are means across four parent tasks of within-parent five-noise medians, relative to each variant's recomputed full-source fine truth. Source coefficient energy in omitted modes rises from 7.93–12.77% at 1× to 57.81–70.06% at 4× and 95.62–97.40% at 16×. Total coefficient norm at each site is preserved. The same paired seeds are reused to isolate the shift; these are development sensitivity results, not independent generalization evidence.

| Omitted-mode amplitude factor | Coarse gate, low-work field error | Frozen fixed PCG, one-fit low-work | Frozen public joint, five-fit low-work | Full-source fixed direct, five-fit larger budget |
| --- | ---: | ---: | ---: | ---: |
| 1× | 0.9888% | 36.4920% | 19.2181% | 1.1873% |
| 4× | 3.4582% | 36.5468% | 18.9894% | 1.9382% |
| 16× | 13.3064% | 35.7457% | 19.0402% | 6.1393% |

Low-work rows use 1.8m products per fit: one fit/30,000 bytes or five fits/30,000 bytes per fit. The larger-budget direct control uses five fits/30,000 bytes/six million products per fit. It is **not eligible as that solver at the low-work cap**; its same-cap comparison is with the fixed coarse control and full-source gate in the saved tables. The full thirty-cap sweep includes coefficient-informed joint, retained, incremental, classical and adaptive fixed choices, all kept frozen.

The identical fixed coarse method reproduces coarse-gate errors at every stress level, with sixteen fewer setup bytes. At the larger budget the gate retains the full-source route, matching its fixed direct baseline; this becomes more accurate than fixed coarse under 4× and 16× stress. Low-work source coefficient error for the coarse model rises from 0.5562 to 1.0225 and 1.2221 relative norm. Accurate recovery of omitted source details is not established.

All setup-inclusive costs remain unchanged because geometry, sensor positions, source dimension and declared methods are fixed. Coarse gate costs 19,320 bytes/1,641,484 products for one fit and 46,616 bytes/8,134,412 products for five. The full-source direct five-fit larger-budget control costs 46,600 bytes/27,777,772 products. Fixed coarse costs sixteen fewer bytes than coarse gate. Reference/candidate evaluation remains offline overhead, under the same cost exclusions as earlier stages.

All 9,900 successful method/cap/noise records satisfy caps and flux; 6,300 unavailable records remain explicit. Maximum successful flux residual is 1.24e-15. Complete-interface restricted-model reference error to independently pooled restricted fits is at most 6.79e-14. This confirms solver correctness **within the biased restricted model**, not its accuracy against stressed full-source truth. Small flux and pooled agreement do not prevent truncation error.

## Implication

The original coarse improvement is conditional on source spectrum. Concentrating energy in omitted modes degrades field accuracy substantially, even with fixed total coefficient strength and correct flux. Elliptic smoothing still allows the coarse route to beat these frozen low-work controls on average in the tested variants; the result does not guarantee per-case superiority or robustness to other spectra. Normalization reduces retained-mode amplitude and changes relative SNR, so the experiment does not attribute every error change solely to one isolated cause.

The next research step is an explicitly costed model-adequacy check or broader/nested source basis, tested on development stress without a truth oracle in the online rule. Retain full/coarse fixed comparators, pay any diagnostic/enrichment cost, and record source-spectrum sensitivity before a separately frozen fresh held-out assessment. No gate, cutoff, prior validation choice or test cohort was retuned in this stage.

Checked files in `examples/` use prefix `coarse_stress_`: [fits](../examples/coarse_stress_fits.csv), [task summaries](../examples/coarse_stress_tasks.csv), [all-cap means](../examples/coarse_stress_summary.csv), [source energy/norms](../examples/coarse_stress_sources.csv), [restricted references](../examples/coarse_stress_references.csv), [manifest](../examples/coarse_stress_manifest.json) and [verification](../examples/coarse_stress_verification.json). Reproduce into a separate directory and run its verifier before comparing the five CSVs and verification report. All original data, source scripts, policies, validation and held-out artifacts remain unchanged.
