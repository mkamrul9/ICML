# Diagnose the six unflagged strong-stress fits

Development stress only; preserve all prior checks, threshold two and policies. Analyze all sixty noisy fits from four development parents and three paired spectral levels, including flagged controls and original-spectrum cases. These are not sixty independent physical cases.

Record the pooled standardized sensor residual, each site's score, sensor counts, true signal scale and noise-to-signal ratio. Truth-based quantities are **offline diagnostics** and cannot enter a deployed check. Compare a per-site maximum at the unchanged threshold, and a deterministic 80/20 sensor partition: refit on 80% of existing noisy observations and score only withheld readings. The partition depends only on sensor seed plus a fixed offset, not stress or truth. Compare a noise-free refit on the same locations to distinguish noise from approximation residual. Wider 144/192 source fits are offline accuracy references.

No candidate check is installed or claimed budget-eligible in this diagnostic. Refitting/withholding changes the fitted operator and must be separately priced and validated before adoption. Results, cost implications and a next-fix recommendation follow after execution.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python scripts/diagnose_adequacy_misses.py --output-dir runs/adequacy_miss
python -m unittest discover -s scripts -p "test_*.py"
```
