# Why the low-work balanced routes remain inaccurate

This is a development/validation-only diagnosis of the [balanced gate](BALANCED_BUDGET_GATE.md). It separates the four-step local inverse error, rank-one response/interface limitation, source-space capacity, flux-repair side effects, and noise/model identifiability. No production solver, frozen policy, earlier artifact or held-out case is changed.

## Diagnostic definitions

Use all four development and eight validation tasks, five noisy repetitions and one separate zero-noise intervention per task. Keep material, sources, sensor positions, ridge and meshes unchanged for the zero-noise intervention. Analyze the three distinct low-work policies: classical sine-PCG/full-flux, public joint PCG, and coefficient-informed joint PCG. The seven low-work cap entries repeat these three numerical policies; do not count repetitions as new physical evidence.

For each public/coefficient rank-one family, compare the joint refit in the three response columns obtained at four PCG iterations, sixteen iterations, and exact inversion. Also refit in the span of all four intermediate iterates, at most twelve directions per region. These are **unbudgeted causal interventions**, not eligible replacements. Compute full-field oracle floors in the four-step and exact-response spaces using the existing flux-feasible map. The oracle uses the complete truth/pooled field and is not an online algorithm.

Compare classical PCG before and after full flux correction, then exact full-source classical solves at one, four and twelve ports. The uncorrected checkpoint is intentionally an **unbalanced diagnostic**, not a valid balanced competitor. Complete-source joint/pooled is the reference. Record local Hessian conditioning, diagonal-scaled conditioning, response residuals and errors, source error, physical/pooled field errors, full flux and joint projected stationarity.

Test an explicit source-model control to identify an affordable next change. Retain the public tensor frequencies `(x < 4, y <= 8)`, `(x < 8, y <= 8)`, or `(x < 8, y <= 12)`, giving 32, 64 or 96 coefficients per region, then solve that restricted inverse exactly with one, four or twelve public sine ports and full flux correction. Excluded coefficients are zero, and errors are measured against the **original full-source physical truth and pooled reference**. No true amplitude or sensor value selects the cutoff.

Coordinate restriction is an explicit modeling prior, not a faster exact solve of the original 192-coefficient inverse. It can introduce bias and lose source detail. The simulator has decaying tensor-frequency coefficients; any promising result is conditional on this distribution and needs broader source tests later.

## Cost interpretation

The coarse-source controls are diagnostic prototypes, not an installed gate or a newly validated final policy. Their numerical implementation restricts the existing local `A`, `B` and `d`, leaves `C`/`e` and the full flux constraint intact, and embeds the recovered coefficients back into 192 coordinates. It uses the original direct cost formula with the actual reduced source dimension and port count, plus public stiffness setup, full flux correction, and a sixteen-byte once-per-horizon model-choice command. The cutoff catalog is public/pre-agreed, like the existing sine-port catalog; no adaptive measurement or selection probe is used.

Index gathers/zero embedding are memory operations excluded under the original cost model. Common FEM/map/system preparation and reference evaluation remain excluded as before. No dense learned source-basis construction, unpriced SVD, oracle field fit or exact full-source reference calculation is charged as if it were part of a cheap control. Every prospective coarse control is separately priced against **all seven original low-work caps including setup**; oracle and diagnostic intervention overhead is not an online performance claim.

## Reproduction

With the pinned dependencies, run from the GitHub folder:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/diagnose_low_work.py --config configs/low_work_diagnostic.json --output-dir runs/low_work_diagnostic
python -m unittest discover -s scripts -p "test_*.py"
```

Definitions and candidate grid are committed before the reported run. Output includes all fits, regional conditioning/response errors, feasible-space oracle floors, seven-cap cost ledgers, task-median summaries and a provenance manifest. Noise repetitions are aggregated within physical tasks before averaging across tasks; the zero-noise intervention is one observation per task. An auditor, results and a next-fix recommendation will be added after execution. Original production/helper fingerprints are checked and held-out roles rejected before context preparation.
