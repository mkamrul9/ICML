# Maximum per-site adequacy check

This switches the experimental paid check to the maximum site standardized residual RMS at the **unchanged threshold of two**, preserving the old pooled check as a separate comparator. No other policy, source-model choice or affordability rule changes. All four development stress parents, three paired spectrum levels and five noise seeds are reused; validation and test contexts are forbidden.

Each site's squared residual sum and count already travel in its sixteen-byte reply. Keeping the site scores instead of immediately pooling adds coordinator arithmetic only, excluded under the existing model. Local prediction work and the two-site check's 48 bytes per fit are identical. Log both site scores and the old pooled score. Coarse solve, initial command, check, any expansion command, full wider solve and flux repair remain paid; no inter-fit factor reuse is introduced. An identified need without enough remaining bytes or products still returns `needs_expansion_unaffordable`.

Compare all thirty original caps against the old pooled check, previous coarse gate, fixed 96/144/192-source solvers and six original frozen comparator groups. The source-model and detector are separate issues; better detection does not make an expansion affordable or guarantee lower physical error.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python scripts/site_adequacy.py --output-dir runs/site_adequacy
python -m unittest discover -s scripts -p "test_*.py"
```

Definitions are committed before running. No threshold retuning or per-case truth-based choice is permitted. Results and an audit command follow after execution. The earlier check and archived results remain unchanged.
