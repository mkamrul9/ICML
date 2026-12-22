# Coefficient-informed fixed ports for variable conductivity

The coefficient-informed basis uses the known regional PDE operators and source shapes. Its construction uses no sensor coordinates, measurements or source amplitudes. On the [variable conductivity benchmark](POISSON_2D_MODULATED.md), six basis vectors recover the full-interface fit to roundoff. They cost 7,728 encoded bytes to set up and 1,632 bytes per fit.

## Reproduce the CPU benchmark

Use the [pinned environment](../requirements-poisson-2d.txt) from the repository root. The checked runs used Python 3.14.0, NumPy 2.3.4 and SciPy 1.17.1 on Windows CPU. With a virtual environment, use its interpreter in the commands.

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_coefficient_ports.py --config configs/poisson_2d_modulated.json --budgets configs/poisson_2d_fixed_budgets.json --ports configs/poisson_2d_coefficient_ports.json --output-dir runs --setup-timing-repeats 101
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS set the variable with export OPENBLAS_NUM_THREADS=1. The [comparison config](../configs/poisson_2d_coefficient_ports.json) adds ranks 5 and 6 to provide matched sine controls and declares the byte caps and reuse counts. The run produces [612 per-seed fits](../examples/poisson_2d_coefficient_ports_fits.csv), a [102-row noisy-case summary](../examples/poisson_2d_coefficient_ports_summary.csv), the [12-row setup spectrum](../examples/poisson_2d_coefficient_ports_spectrum.csv) and a [21-row total-byte comparison](../examples/poisson_2d_coefficient_ports_caps.csv). The repository test suite should pass. The optional timing prints separately from the deterministic CSVs.

## Construction and setup cost

Each site computes the maps from its existing regional finite-element responses. Its outward reaction has the form $F_i c_i+G_i t$, where $c_i$ are local source coefficients and $t$ is the common nodal trace. It sends the upper triangle of $G_i$ and all of $F_i$. The coordinator forms the source-to-trace matrix

$$T=-\left(G_L+G_R\right)^{-1}\begin{bmatrix}F_L&F_R\end{bmatrix}.$$

It computes the Cholesky solve against the six source columns, takes a thin SVD of $T$, then broadcasts the first $r$ left singular vectors to each site. The columns use equal weights per unit source coefficient. The resulting basis is fixed for all sensor placements, observations and noise seeds on that PDE and source space. The code verifies that the traces computed from the uploaded maps match the separately assembled pooled unit-source responses.

The fit uses the same Galerkin projection for trace values and flux multipliers as the sine controls. If the columns of a port span all of $T$, the fully balanced trace for any $c$ lies in the port. At fixed $c$, the projected flux equation has a unique trace because the sum of the two reaction operators is positive definite on the interface. Thus the reduced and full problems have the same feasible fields and the same inverse optimum. Here $T$ has six columns and six nonzero singular values. Rank six is an exact control for this finite source space. A change in the admissible source shapes, material profile or mesh would require rebuilding the port and paying setup again.

For 23 trace degrees of freedom, each site uploads 276 upper-triangle matrix entries and 69 source-response entries in binary64. Both uploads total **5,520 bytes**. The two basis downloads total **368 bytes per retained vector**. Online payload matches a binary64 sine basis of the same rank. At rank six, setup is 5,520 + 2,208 = **7,728 bytes**, and $n$ fits cost $7,728+1,632n$ bytes. The public sine policies have zero measured basis setup traffic because both sites already know their bases. Wire counts exclude network framing, format negotiation and any exchange needed to agree on geometry, bases or source definitions. The setup matrices are derived from local materials. They could reveal properties of those materials.

One warmed local CPU measurement put median rank-six setup at approximately **0.51 ms** over 101 repetitions. This times reaction-map extraction, serializing uploads, the coordinator solve and SVD, and basis encoding and decoding. It starts after the regional finite-element response solves that both sets of policies use and excludes network time. The per-fit work comparison uses the same Jacobi updates and right-hand-side counts as the [fixed budget sweep](FIXED_BUDGETS_2D.md).

## Matched online bytes

These are median relative field differences to the pooled fit over the five noisy seeds, with direct local elimination. The two fixed bases in each row use the same online bytes.

| Rank | Online bytes per fit | Coefficient setup | Public sine error | Coefficient-informed error |
| --- | ---: | ---: | ---: | ---: |
| 3 | 528 | 6,624 B | 0.894% using source modes | 0.746% |
| 4 | 832 | 6,992 B | 0.893% | 0.272% |
| 5 | 1,200 | 7,360 B | 0.805% | 0.0217% |
| 6 | 1,632 | 7,728 B | 0.751% | $8.66\times10^{-16}$ relative |

Across all six fits with direct elimination, the rank-six field error relative to pooled was at most $1.46	imes10^{-15}$, and the maximum unprojected flux imbalance was $1.07	imes10^{-16}$. With 16 Jacobi steps at rank six, the median field error is still 1.249%, matching the full-interface run at the same step count. The fixed port removes trace truncation in this case while the inexact local elimination remains visible. The [per-seed CSV](../examples/poisson_2d_coefficient_ports_fits.csv) includes the original local work counts, sampled-reference errors and unprojected flux residuals.

## Matched total bytes, with setup paid once

The cap table compares direct local fits only. For each cap it reports the lowest observed median error within each policy family. Differences below $10^{-12}$ count as roundoff ties, where the cheaper policy wins. The same five noisy seeds estimate the errors in each row. The 25-fit totals project communication under reuse, without running 25 new inverse problems. These are descriptive comparisons across fixed configurations.

| Fits | Total encoded cap | Best public policy | Best coefficient-informed policy |
| ---: | ---: | --- | --- |
| 1 | 5,568 B | First 12 modes, 0.0795% | No rank fits after setup |
| 1 | 9,384 B | Full binary32, $1.67\times10^{-8}$ relative | Rank 6 at 9,360 B, roundoff |
| 5 | 8,160 B | First 6 modes, 0.751% | Rank 2 at 7,696 B, 0.773% |
| 5 | 13,440 B | First 8 modes, 0.243% | Rank 5 at 13,360 B, 0.0217% |
| 5 | 27,840 B | First 12 modes, 0.0795% | Rank 6 at 15,888 B, roundoff |
| 25 | 13,200 B | Source modes, 0.894% | Rank 1 at 8,688 B, 1.028% |

The 24-byte margin over full binary32 for one fit is specific to the encoded payloads. The coefficient protocol adds four setup messages, so framing alone could change the order. The larger reuse comparison shows where the basis pays off. For example, five fits require 15,888 bytes at rank six versus 93,840 bytes for the full binary64 reference, with both solutions matching pooled at roundoff. Very tight caps still favor the public bases. The full [cap CSV](../examples/poisson_2d_coefficient_ports_caps.csv) includes these regimes and the other declared caps.
