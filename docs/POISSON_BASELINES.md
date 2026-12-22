# 1D inverse Poisson baselines

Three methods reconstruct constant source strengths on two regions from sparse temperature or concentration measurements. They use the same conductivity and measurements. The pooled finite-element solve and the full-interface solve are independent implementations of the same finite-dimensional inverse problem. The local-only reference deliberately uses a homogeneous artificial boundary, as a check on what happens when no interface information is shared.

## Problem and exact response

Split $[0,1]$ at a mesh node. Each region has length $L_i$, known positive conductivity $a_i$, and unknown constant source $f_i$. Set $u(0)=u(1)=0$. In each region, use $s$ as distance from its exterior boundary toward the interface, and let the common interface value be $t$.

$$-a_i u_i''=f_i,\quad
u_i(s)=\frac{s}{L_i}t+\frac{s(L_i-s)}{2a_i}f_i,\quad
q_i=a_i u_i'(L_i)=\frac{a_i}{L_i}t-\frac{L_i}{2}f_i.$$

The opposite orientation of the two local coordinates is already included in the outward convention for $q_i$. Balance requires $q_1+q_2=0$. The manufactured reference state uses $t=(\sum_i L_i f_i/2)/(\sum_i a_i/L_i)$. Sensor nodes are interior to their region and chosen deterministically at approximately even spacing. The config's standard deviation is applied to a seeded Gaussian perturbation of each training measurement. Held-out nodes use the exact noiseless field. Training fits the unweighted sum of squared sensor errors plus the same coefficient ridge term across both methods. This is a fixed benchmark convention even when the measured noise scales differ.

## Numerical methods

| Method | Calculation | Information available |
| --- | --- | --- |
| Pooled FEM | Assemble the P1 finite-element stiffness matrix, solve two tridiagonal systems for unit source responses, and fit the two source coefficients by ridge least squares. | All training measurements. It is the centralized reference, so no federated payload is assigned. |
| Full interface | Each site forms and serializes its contribution to a two-by-two Schur system in interface value and flux multiplier. The coordinator sums these contributions, solves for the interface pair, and sends it to both sites. Each site recovers its source and field locally. | The coordinator receives fixed-order aggregate coefficients, with sensor records held locally by the solver. |
| Local zero trace | Each site fits its source with $t=0$ and combines the two fields for evaluation. | Own sensor data and prescribed zero boundary values. No message. The assembled field is continuous at the split and is generally out of flux balance. |

With a regional loss $J_i=\frac12 A_i f_i^2+B_i f_i t+\frac12 C_i t^2-d_i f_i-e_i t+\mathrm{const}$, set $\beta_i=L_i/2$, $\gamma_i=a_i/L_i$ and use $p\sum_i(\gamma_i t-\beta_i f_i)$ in the Lagrangian. Eliminating $f_i$ gives

$$K_i =
\begin{pmatrix}
C_i-B_i^2/A_i & \gamma_i+B_i\beta_i/A_i\\
\gamma_i+B_i\beta_i/A_i & -\beta_i^2/A_i
\end{pmatrix},
\quad
b_i =
\begin{pmatrix}
e_i-B_i d_i/A_i\\
\beta_i d_i/A_i
\end{pmatrix}.$$

The coordinator solves $(\sum_i K_i)(t,p)^\top=\sum_i b_i$, then site $i$ recovers $f_i=(d_i-B_i t+\beta_i p)/A_i$. Every region needs $A_i>0$ and the assembled reduced system must be nonsingular. The reference uses nodal sensors because the mesh is fitted to the conductivity jump. For this manufactured piecewise quadratic state, the exact flux-form P1 equations recover the exact values at nodes: on each element with constant $a_i$, the integral against a constant test gradient depends on the two endpoint values. Off-grid interpolation would add approximation error and is outside this baseline.

The message directions total **112 encoded bytes**: two uploads of five binary64 numbers and two replies of two binary64 numbers. Client identity, transport framing, setup traffic and optional reconstruction exports are outside this in-process simulation. The coefficients depend on site data. The protocol does not provide a formal privacy guarantee.

## Run and verify

From the repository root, with Python 3.11 or later and only the standard library:

~~~sh
python scripts/poisson_1d.py --config configs/poisson_1d.json --output runs/poisson_1d.csv
python -m unittest discover -s scripts -p "test_*.py"
~~~

Expect 21 data rows (three methods over seven case/seed pairs) and five tests across the repository. The CLI also checks pooled and full-interface agreement on the recovered sources, interface value and every mesh node at relative tolerance $10^{-9}$ and absolute tolerance $10^{-10}$. Unit tests check an independent closed form on three meshes, case coverage, flux balance, and serialized message size. The [checked CSV](../examples/poisson_1d.csv) records the expected values. Near-roundoff residuals can vary across machines. Compare those with the documented absolute tolerance.

| Case | Full-interface relative field error | Local-only relative field error |
| --- | ---: | ---: |
| Uniform conductivity, noiseless | Below $10^{-12}$ | 48.48% |
| Conductivity contrast 8:1, noiseless | Below $10^{-12}$ | 46.62% |
| Conductivity contrast 8:1, 12 versus 3 sensors, noisy, five seeds | 0.22%–1.17% | 47.39%–47.94% |

In the noiseless cases, both coupled methods recover the true source coefficients to numerical precision. The full-interface absolute flux imbalance stays below $10^{-12}$ in all configured cases. The local-only comparator isolates the cost of imposing the wrong interface condition and can be weaker than a tuned local boundary heuristic. These synthetic results check the reference and the sign conventions. A multidimensional interface, approximate local solutions, and budgeted communication are needed for a comparison of allocation methods.
