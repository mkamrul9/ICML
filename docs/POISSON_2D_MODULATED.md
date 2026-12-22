# 2D inverse Poisson with conductivity varying along the interface

The material profiles change along the shared vertical interface. The discrete reference still matches the pooled inverse fit, while low-dimensional interface policies now have measurable errors even with direct local solves. This extends the [constant-material case](POISSON_2D.md) and uses the same [fixed budgets](FIXED_BUDGETS_2D.md).

## Reproduce the CPU runs

From the repository root, use the [pinned CPU dependencies](../requirements-poisson-2d.txt) and Python 3.11 or later. The checked run used Python 3.14.0, NumPy 2.3.4 and SciPy 1.17.1 on Windows. If using a virtual environment, use its Python interpreter in the commands.

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d.py --config configs/poisson_2d_modulated.json --output runs/poisson_2d_modulated.csv --refinement-output runs/poisson_2d_modulated_refinement.csv
python scripts/poisson_2d_fixed_budgets.py --config configs/poisson_2d_modulated.json --budgets configs/poisson_2d_fixed_budgets.json --summary-case modulated_noisy --output runs/poisson_2d_modulated_budgets.csv --summary-output runs/poisson_2d_modulated_budgets_summary.csv
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS set the variable with export OPENBLAS_NUM_THREADS=1. The [case config](../configs/poisson_2d_modulated.json) records the meshes, material profiles, source modes, sensor counts, seeds, noise and ridge. It uses the original [budget config](../configs/poisson_2d_fixed_budgets.json). Expect [18 inverse-fit rows](../examples/poisson_2d_modulated.csv), [three refinement rows](../examples/poisson_2d_modulated_refinement.csv), [324 per-seed budget rows](../examples/poisson_2d_modulated_budgets.csv), a [54-row budget summary](../examples/poisson_2d_modulated_budgets_summary.csv), and 12 passing tests. The summary covers the five noisy seeds. Roundoff can differ across numerical libraries and hardware.

## Benchmark design

Use the existing $30\times24$ mesh of the unit square with a split at $x=0.4$, zero exterior Dirichlet conditions, and an unknown source in each strip with sine modes 1, 2 and 4. Change the two regional conductivity profiles to

$$
a_L(y)=1+0.55\cos(5\pi y)+0.20\cos(9\pi y),\qquad
a_R(y)=8[1-0.45\cos(3\pi y)+0.25\cos(7\pi y)] .
$$

The coefficient sums give positive lower bounds of 0.25 and 2.4, respectively. The y variation couples sine modes. As a check, the sampled fine-reference trace has 3.46% relative Euclidean residual after orthogonal projection onto the three source modes. The unit test requires leakage greater than 3%. The forward source space still has six coefficients, so a fixed basis constructed from forward response traces could exploit that low-dimensional prior if its construction and information cost are accounted for.

The Q1 stiffness is the sum of two regional contributions. With $\chi_i$ a strip indicator and the x direction stored fastest, contribution $i$ is $M_y(a_i)\otimes K_x(\chi_i)+K_y(a_i)\otimes M_x(\chi_i)$. The weighted y integrals use eight-point Gauss quadrature per cell. The pooled method assembles both contributions on the global grid. The regional solve assembles each strip independently and sends the same condensed interface system as in the constant-material case. Flux error is the infinity norm of the assembled weak nodal reactions.

The sensor reference and held-out field come from a separate $240\times192$ forward solve with the known source coefficients. Its grid is eight times finer in both directions. The coarse sensor points coincide with fine-grid nodes. The CSV fields ending in truth or reporting reconstruction error refer to this numerical proxy. Agreement with the pooled inverse solution is verified independently using the coarse systems. As a reference sensitivity check, the forward field difference to the fine solution fell from 0.285% to 0.0601% to 0.0120% on $30\times24$, $60\times48$ and $120\times96$ meshes. These are differences to a finite reference mesh.

## Full-interface verification

Across one noiseless and five noisy runs, the maximum pooled versus full-interface field difference was $6.59\times10^{-17}$ and the maximum source coefficient difference was $1.40\times10^{-14}$. The maximum full-interface flux imbalance was $1.10\times10^{-16}$. The script checks every field node including the trace, the coefficients and the objective with relative tolerance $10^{-9}$ and absolute tolerance $10^{-10}$. The previous constant-material inverse fits, mesh check and budget sweep also reproduced their checked CSVs byte for byte.

## Fixed-budget comparison

The table shows the median relative field difference to the pooled fit over the five noisy seeds. The flux column is the maximum unprojected residual across those seeds. Payload includes encoded messages in both directions. The [budget guide](FIXED_BUDGETS_2D.md) explains the local work counter and costs excluded from this simulation.

| Interface | Local solve | Payload | Field error to pooled | Max flux residual |
| --- | --- | ---: | ---: | ---: |
| Full binary64 | Direct | 18,768 B | $1.13\times10^{-15}$ | $9.11\times10^{-17}$ |
| Full binary32 | Direct | 9,384 B | $1.67\times10^{-8}$ | $1.58\times10^{-8}$ |
| First three sine modes | Direct | 528 B | 2.204% | $8.01\times10^{-3}$ |
| Source modes 1, 2 and 4 | Direct | 528 B | 0.894% | $5.55\times10^{-3}$ |
| First four sine modes | Direct | 832 B | 0.893% | $5.57\times10^{-3}$ |
| First eight sine modes | Direct | 2,688 B | 0.243% | $2.01\times10^{-3}$ |
| First twelve sine modes | Direct | 5,568 B | 0.0795% | $1.08\times10^{-3}$ |
| Source modes 1, 2 and 4 | 16 Jacobi steps | 528 B | 1.644% | $5.75\times10^{-3}$ |
| Source modes 1, 2 and 4 | 64 Jacobi steps | 528 B | 0.895% | $5.55\times10^{-3}$ |
| Full binary64 | 16 Jacobi steps | 18,768 B | 1.249% | $9.02\times10^{-17}$ |
| Full binary64 | 64 Jacobi steps | 18,768 B | 0.00746% | $1.14\times10^{-16}$ |

With the 528-byte source-mode policy, more local work eventually reaches the direct solve's compression error. At full width, the extra work reduces inverse error even though the flux already balances at 16 steps. That separates the two effects the proposed allocation rule would have to estimate. Binary32 is a strong simple control at its larger payload. The five noisy pooled fits have a median 0.920% field error to the fine reference. The budget table measures deviation from the pooled solution, which can be far smaller than the error against the field used to generate observations.
