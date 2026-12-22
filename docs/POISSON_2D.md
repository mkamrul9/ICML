# 2D inverse Poisson baselines

The pooled finite-element fit and the full-interface fit solve the same inverse problem on a rectangular mesh. The pooled fit assembles a global PDE matrix. The full-interface fit eliminates each site's interior variables, exchanges the complete interface system, and reconstructs each site's field locally. A third method, local zero trace, fits each site independently with zero values on the artificial boundary. It gives a reference for the cost of omitting coupling.

## Reproduce the CPU run

From the repository root, use Python 3.11 or later. The checked output was produced with Python 3.14.0, NumPy 2.3.4 and SciPy 1.17.1 on Windows. Use an existing environment with the pinned versions or create a virtual environment.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe scripts/poisson_2d.py --config configs/poisson_2d.json --output runs/poisson_2d.csv --refinement-output runs/poisson_2d_refinement.csv
.\.venv\Scripts\python.exe -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS, use .venv/bin/python and set OPENBLAS_NUM_THREADS=1 with export. With a preinstalled environment, use its Python interpreter for the run and test commands. The experiment runs on a CPU.

Expect **21 inverse-fit rows, three mesh-refinement rows and a passing repository test suite**. Compare the run to the [inverse-fit CSV](../examples/poisson_2d.csv) and the [refinement CSV](../examples/poisson_2d_refinement.csv). Near-roundoff differences can vary with the linear algebra library and hardware. The script fails if the pooled and full-interface coefficients, all field nodes or the objective differ beyond relative tolerance $10^{-9}$ and absolute tolerance $10^{-10}$, or if either assembled interface reaction imbalance exceeds $10^{-10}$.

Each entry of the configuration's mesh list gives the number of x cells, the number of y cells, and the x-cell index of the material interface. The configuration also records both conductivities, the source coefficient vectors, the sensor placement seed, training noise scales and seeds, and the ridge parameter. The three methods use identical sensors and noise within each case and seed. The noisy case holds the placements fixed across seeds. Held-out metrics use noiseless manufactured values at nonsensor interior nodes, excluding the interface.

## Manufactured problem

On the unit square, impose $u=0$ on the outer boundary and solve $-\nabla\cdot(a_i\nabla u_i)=f_i$ in each of two strips meeting at a straight vertical interface. The two outward conductive derivatives $a_i\partial_{n_i}u_i$ sum to zero across the interface, and the field has a common value there. The conductivity $a_i$ is known and constant within each strip.

The source $f_i(y)=\sum_n c_{in}\sin(n\pi y)$ is unknown only through the coefficients $c_{in}$. The benchmark uses modes 1, 2 and 4. Let $s$ be distance from a strip's exterior vertical edge toward the shared interface, $L_i$ its width, and $k=n\pi$. The mode of the manufactured solution in strip $i$ is

$$u_{in}(s)=t_n\frac{\sinh(ks)}{\sinh(kL_i)}
+\frac{c_{in}}{a_i k^2}
\left[1-\frac{\cosh(k(s-L_i/2))}{\cosh(kL_i/2)}\right],\qquad
t_n=\frac{\sum_i(c_{in}/k)\tanh(kL_i/2)}{\sum_i a_i k\coth(kL_i)}.$$

This formula generates sensor values and provides an independent continuum solution for refinement. The finite-element discretization uses bilinear elements on a conforming tensor mesh with the split on a grid line. Element stiffness is assembled by tensor products, and the sine load is integrated with eight-point Gauss quadrature in y. All three methods use the same unweighted squared training loss and ridge penalty. The local-only fit fixes the interface trace at zero and solves each side independently of flux balance.

## From local PDE solves to the shared interface system

The pooled reference assembles the entire Dirichlet operator, solves six unit-source problems, and fits the coefficient vector by augmented least squares. The regional reference instead computes the independent source response $U_i$ and trace lift $H_i$. Its field is $U_i c_i+H_i t$. At an interface node the residual of the original stiffness equation is the weak outward conormal reaction $F_i c_i+G_i t$. Adding the two regional residuals and requiring zero is the conforming FEM flux-balance equation. The reported flux metric is the infinity norm of this vector of weak nodal reactions.

Let $P_i$ and $T_i$ be the source response and trace lift restricted to local sensor rows. For ridge $\alpha$ and local measurements $y_i$, define

$$A_i=P_i^\top P_i+\alpha I,\quad B_i=[P_i^\top T_i,\ F_i^\top],\quad
C_i=\begin{bmatrix}T_i^\top T_i&G_i^\top\\G_i&0\end{bmatrix},
\quad d_i=P_i^\top y_i,\quad e_i=(T_i^\top y_i,\,0).$$

With $z=(t,p)$ for the trace and flux-balance multiplier, each site transmits the symmetric matrix $C_i-B_i^\top A_i^{-1}B_i$ and vector $e_i-B_i^\top A_i^{-1}d_i$. The coordinator sums the contributions and solves the resulting interface system. Each site then recovers $c_i=A_i^{-1}(d_i-B_i z)$ and its field. The local code applies $A_i^{-1}$ by solving against several right-hand sides. This follows the saddle-system structure in [the equation comparison](EQUATION_COMPARISON.md).

With $q$ trace degrees of freedom, the interface system has dimension $d=2q$. Each of two sites uploads $d(d+1)/2+d$ binary64 values and receives $d$ binary64 values. For $q=23$, the encoded payload totals **18,768 bytes**. These are the actual encoded message lengths for the in-process exchange. The count excludes network framing, setup negotiation and optional field collection for evaluation. The summaries are data-dependent and the experiment provides no formal privacy guarantee. This dense full-interface exchange grows quadratically with trace size and is a reference for future compressed methods.

## Verified results

| Check | Observed |
| --- | ---: |
| Largest nodal difference between full-interface and pooled fields, including the trace | $6.94\times10^{-17}$ |
| Largest source-coefficient difference between full-interface and pooled fits | $1.40\times10^{-14}$ |
| Largest full-interface nodal flux imbalance | $1.17\times10^{-16}$ |
| Relative field error to truth, five noisy contrast runs | 0.55%–1.33% |
| Relative source coefficient error to truth, same five runs | 2.85%–14.24% |
| Relative field error of local zero-trace baseline, same five runs | 37.42%–37.65% |

The continuum and discrete solutions differ even in the noiseless cases. With the true source coefficients held fixed, mesh refinement reduces the forward nodal relative $L^2$ error from $3.407\times10^{-3}$ to $8.459\times10^{-4}$ to $2.111\times10^{-4}$ on 20-, 40-, and 80-cell square meshes. The observed rates are 2.01 and 2.00. The greater source error in the noisy tests illustrates why agreement between inverse solvers and accuracy against ground truth are reported separately.

The comparison verifies an exact numerical reference for a two-strip geometry with a multi-degree-of-freedom interface. The [fixed budget experiment](FIXED_BUDGETS_2D.md) compares reduced messages and approximate local fits against the same reference and sensor split. The [variable conductivity benchmark](POISSON_2D_MODULATED.md) repeats the comparison when the interface modes are coupled.
