# Fixed communication and local solve budgets for 2D Poisson

This experiment reduces interface messages and stops local elimination early in the [verified 2D reference](POISSON_2D.md). It preserves the mesh, inverse objective, sensors, noise and paired seeds. The pooled fit measures numerical error, and the analytical field measures reconstruction error.

## Reproduce

Use the same pinned environment as the [2D reference](POISSON_2D.md). The checked run used Python 3.14.0, NumPy 2.3.4 and SciPy 1.17.1 on Windows CPU. From the repository root:

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_fixed_budgets.py --config configs/poisson_2d.json --budgets configs/poisson_2d_fixed_budgets.json --output runs/poisson_2d_fixed_budgets.csv --summary-output runs/poisson_2d_fixed_budgets_summary.csv
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS set the variable with export OPENBLAS_NUM_THREADS=1. Use the virtual environment interpreter if installed in one. The run produces [378 per-seed rows](../examples/poisson_2d_fixed_budgets.csv) and a [54-row noisy-case summary](../examples/poisson_2d_fixed_budgets_summary.csv). The summary reports medians for errors and maxima for residuals over five seeds. Expect nine passing tests. Results near roundoff can vary with BLAS and platform.

## Design and accounting

- **Complete interface.** Exchange the full nodal trace and multiplier system in binary64, with binary32 as a lower-precision control. Uploads and replies are rounded on the wire. The coordinator solves in binary64 after decoding.
- **Fixed low sine modes.** Retain the first 1, 2, 3, 4, 8 or 12 discrete Dirichlet sine modes for the trace and flux multiplier. Flux balance is enforced in the retained directions. The evaluation also checks the omitted directions.
- **Source-informed sine control.** Retain modes 1, 2 and 4. Those are the known source modes in this benchmark. This is a strong control because the constant conductivity within each strip allows the discrete physics to separate into y modes. The policy does not use source amplitudes.
- **Fixed local solve work.** For each of the nine interface policies, use direct elimination or 1, 4, 16, 64 or 128 zero-start damped Jacobi steps on each local elimination right-hand side. The underlying Q1 PDE factorizations stay exact. The inexactness is in the small inverse-fit block, which isolates optimization error from PDE discretization error.

For a trace basis $V$, lift the reduced interface vector by $Z=\mathrm{diag}(V,V)$. Replace $B_i,C_i,e_i$ in the [local inverse system](POISSON_2D.md) by $B_iZ,Z^\top C_i Z,Z^\top e_i$ before condensation. The full interface uses the identity. For inexact elimination, scale $A_i$ by the inverse square root of its diagonal on both sides. Use a Jacobi step size equal to the reciprocal of the largest absolute row sum of the scaled matrix. The fixed iteration count keeps the approximate inverse linear and symmetric up to roundoff. Local source recovery uses the same approximate inverse as condensation.

For $k$ retained trace directions, each site sends the upper triangle and right-hand side of a symmetric matrix of order $2k$ and receives $2k$ entries. Payload counts both encoded uploads and replies, with the basis and wire format agreed in advance. It excludes basis setup and network framing. The work counter is the number of Jacobi updates summed across sites and right-hand sides, $2s(2k+1)$ for $s$ steps. It excludes setup, the common PDE factorization, projection and coordinator work. Direct controls have a blank Jacobi work column. The counter does not compare the runtime of Jacobi and direct elimination.

The diagnostic evaluates the original KKT equations. It reports local stationarity $\max_i\|A_i c_i+B_i z-d_i\|_\infty$ and both halves of the unprojected interface residual: trace stationarity and flux imbalance. The latter measures weak nodal reactions. Source error to the pooled fit is the Euclidean difference of source coefficients relative to the pooled coefficients.

## Results

The field error is the median relative difference to the pooled fit over the five noisy contrast seeds. Flux is the largest nodal reaction imbalance across those seeds.

| Interface policy | Local solve | Payload | Field error to pooled | Max flux residual |
| --- | --- | ---: | ---: | ---: |
| Full binary64 | Direct | 18,768 B | $1.17\times10^{-15}$ | $1.08\times10^{-16}$ |
| Full binary32 | Direct | 9,384 B | $1.08\times10^{-8}$ | $1.47\times10^{-8}$ |
| First three sine modes | Direct | 528 B | 0.459% | $1.59\times10^{-3}$ |
| First four sine modes | Direct | 832 B | $9.72\times10^{-16}$ | $7.11\times10^{-17}$ |
| Source modes 1, 2 and 4 | Direct | 528 B | $9.90\times10^{-16}$ | $6.94\times10^{-17}$ |
| Full binary64 | 1 Jacobi step | 18,768 B | 20.54% | $7.46\times10^{-17}$ |
| Full binary64 | 16 Jacobi steps | 18,768 B | 0.331% | $6.59\times10^{-17}$ |
| Full binary64 | 64 Jacobi steps | 18,768 B | $1.85\times10^{-7}$ | $1.35\times10^{-16}$ |
| First three sine modes | 16 Jacobi steps | 528 B | 0.530% | $1.77\times10^{-3}$ |

At the same 528-byte payload, the first three modes omit mode 4 while the source-informed basis retains it. The latter agrees with the pooled solution because the manufactured problem has separable physics and known source modes. With one Jacobi step, both the complete and source-informed interfaces balance flux. Their median field error to pooled is still 20.54%, and the largest local stationarity residual is $7.12\times10^{-4}$. Increased message resolution cannot fix that local error. With a direct local solve, the first-three-mode run still leaves a measurable omitted flux residual.

The noisy pooled fit itself has a median field error to manufactured truth of 1.14%. Agreement with the discrete inverse optimum and accuracy against truth answer different questions. The small inverse block can be solved directly. Jacobi here is an error stress test. Before evaluating an adaptive policy, keep these controls and add a case where known source modes no longer span the interface response, such as conductivity that varies along the interface. The FedPINN comparison remains a separate milestone in [the roadmap](ROADMAP.md).
