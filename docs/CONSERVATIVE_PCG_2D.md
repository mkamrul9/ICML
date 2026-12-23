# Flux balance after PCG on the harder 2D benchmark

A final full-interface correction balanced the weak flux on all 150 feasible adaptive fits. The largest residual was $9.89\times10^{-17}$. The correction holds the recovered sources fixed. It therefore restores physical balance for those sources while leaving the inverse fit approximate. In this sweep every corrected adaptive fit had higher field error to the pooled solution than its own pre-correction field.

The [joint fitting follow-up](JOINT_PCG_2D.md) lets the sources change while enforcing the full flux constraint. It measures the resulting accuracy and extra communication at the same caps.

## Reproduce locally

Run from the repository root with the [pinned CPU dependencies](../requirements-poisson-2d.txt). The checked run used Windows, Python 3.14.0, NumPy 2.3.4 and SciPy 1.17.1.

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_conservative.py --config configs/poisson_2d_hard.json --budgets configs/poisson_2d_hard_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_hard_adaptive.json --output-dir runs
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS, set the thread limit with `export OPENBLAS_NUM_THREADS=1`. Expect 35 passing tests. The tests for this step check the full and projected flux equations, encoded byte counts, and budget reservation on the harder problem.

| Checked output | Contents |
| --- | --- |
| [Adaptive fits](../examples/poisson_2d_hard_conservative_pcg_fits.csv) | 570 feasible runs, showing setup, fit and correction costs separately and giving per-seed errors before and after correction |
| [Fixed sweep](../examples/poisson_2d_hard_conservative_pcg_fixed.csv) | 529 candidates, with the median field errors and maximum flux imbalance across the same five seeds |
| [Matched caps](../examples/poisson_2d_hard_conservative_pcg_summary.csv) | 360 rows across 30 scenarios, with setup included and empty result fields when a method is infeasible |

## Flux correction

The [PCG condensation](ADAPTIVE_PCG_2D.md#how-the-local-solver-fits-into-the-interface-equations) substitutes approximate source recoveries into the inverse Lagrangian. Stationarity of that substituted system permits a nonzero weak flux residual in the original equations, even along the retained multiplier modes.

After the last PCG checkpoint, freeze the recovered source coefficients $c_i$. In the original, unprojected system, site $i$'s outward weak reaction is $F_i c_i+G_i t$, where $t$ is the shared trace. Here $F_i$ is the source-to-reaction map and $G_i$ is the symmetric trace stiffness from the local forward model. Add the outward reactions from both sites and solve for the replacement trace.

$$
\left(\sum_i G_i\right)t=-\sum_i F_i c_i .
$$

The sum of trace stiffnesses is positive definite on the interior trace nodes with the boundary conditions used here, so the coordinator uses a Cholesky solve. Each site reconstructs its field from the returned trace and its own source coefficients. The exact correction uses the full 39-node trace even when the PCG fit retains one mode.

For smaller budgets, a projected variant holds the trace in the retained basis $V$.

$$
\left(V^\top\left(\sum_i G_i\right)V\right)a
  =-V^\top\sum_i F_i c_i,\qquad t=Va .
$$

The fit checks the reconstructed field with the original regional reaction operators. The full correction enforces $\lVert\sum_i(F_i c_i+G_i t)\rVert_\infty\le10^{-10}$. The projected variant enforces the corresponding tolerance after applying $V^\top$. Unrepresented reactions remain visible in the full residual. The pooled fit is used only for evaluation.

## Budget accounting

The [hard-case configurations](../configs/poisson_2d_hard_adaptive.json) keep the two regional blocks of 192 source coefficients, five paired noise seeds, one- and five-fit setup horizons, five byte caps, and three modeled work caps. All candidates face both caps. Fixed PCG and Cholesky are evaluated without correction and with each correction. The unrepaired Jacobi sweep remains a control. The best feasible fixed rows are selected retrospectively by median field error within each category. The best fully balanced category requires a maximum full flux residual at or below $10^{-10}$ across the five seeds, so an already exact fixed fit can qualify without a correction.

- **Full correction.** For the public sine basis, the two sites upload the upper triangles of their $39\times39$ trace stiffnesses once. This costs 12,480 binary64 payload bytes plus local stiffness formation. The coefficient-informed basis reuses the summed stiffness already included in its paid setup. Each fit sends a four-byte command per site, uploads 39 source-load values per site, and returns 39 trace values per site, for 1,256 bytes across both sites. The local work charges $qm$ modeled products per site for forming the load, with $q=39$ and $m=192$.
- **Projected correction.** Each site packs the upper triangle of $V^\top G_iV$ and its projected source load. The coordinator returns $r$ trace coefficients. With $r$ retained modes the cost is $2[4+8(r(r+1)/2+2r)]$ bytes and $2(qm+2qr+q^2r+qr^2)$ local modeled products for load formation, projection and trace lifting. This is 56 bytes at rank one, with no additional setup.
- **Reservation.** Setup is deducted once over the reuse horizon. With the remainder divided evenly across fits, the adaptive controller reserves the closing correction before accepting a checkpoint, sending a probe or widening the port. The recorded fit cost includes the original control, probe and PCG exchange, and the recorded correction cost includes the closing transfer. The fixed methods use the same setup and correction formulas. Coordinator work, common finite-element preparation and network framing remain outside the modeled local arithmetic and encoded payload counts.

## Comparison at the original caps

The following five-fit case has a total cap of 150,000 bytes and 6 million modeled local products per fit before setup. Relative field error to pooled is the median across seeds. Full weak flux is the maximum across seeds of the full-interface infinity norm. Total bytes include setup.

| Method | Total bytes | Field error to pooled | Max full weak flux |
| --- | ---: | ---: | ---: |
| Fixed Jacobi, uncorrected | 560 | 18.40% | 0.00833 |
| Fixed PCG, uncorrected | 560 | 4.09% | 0.01747 |
| Adaptive public PCG, uncorrected | 2,520 | 4.09% | 0.01747 |
| Adaptive public PCG, projected correction | 2,800 | 18.07% | 0.02060 |
| Fixed PCG, projected correction | 840 | 18.07% | 0.02060 |
| Adaptive public PCG, full correction | 21,280 | 19.05% | $4.34\times10^{-17}$ |
| Fixed PCG, full correction | 19,320 | 19.05% | $4.34\times10^{-17}$ |
| Fixed rank-12 Cholesky, uncorrected | 27,840 | 0.05214% | $7.13\times10^{-4}$ |
| Fixed rank-12 Cholesky, full correction | 46,600 | 0.03497% | $1.56\times10^{-17}$ |

The corrected adaptive public fit used 29.05 million modeled local products across the five fits. Fixed PCG reached the same corrected field and flux residual with 19.91 million modeled products. Fixed rank-12 Cholesky with full correction used 27.78 million modeled products and had the lowest field error among feasible fully balanced fits at this cap. The adaptive coefficient basis's 147,264-byte setup leaves too little traffic for full correction at this cap.

At the 1,632-byte single-fit cap and 1.8 million local products, the adaptive projected correction used 296 bytes. It reduced the full flux residual from 0.00883 to 0.00474 and increased field error from 15.52% to 22.39%. Full correction was infeasible. Across all 210 feasible adaptive projected fits, the largest retained residual was $3.59\times10^{-17}$ and the largest full residual was 0.0338. The table above shows a case where projecting actually increased the full residual.

The full correction gives an exactly balanced forward field for the recovered sources. Its large field-error increase after adaptive PCG shows that source accuracy and conservation need to be evaluated together. The current evidence supports the correction as a way to enforce conservation at a measured cost. Improving the inverse estimate would require updating the sources while enforcing the flux constraint during the fit.
