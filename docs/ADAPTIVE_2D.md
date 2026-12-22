# Adaptive local work and interface width

The controller tries to identify whether incomplete local elimination or missing interface directions is the larger obstacle. It chooses between advancing the regional Jacobi solves and adding interface modes. The experiment uses the same five noisy seeds and material profiles as the [variable conductivity benchmark](POISSON_2D_MODULATED.md). Fixed controls beat both adaptive variants at every tested cap, including the comparison restricted to fixed Jacobi solves.

## Run on CPU

Use the [pinned 2D dependencies](../requirements-poisson-2d.txt) and Python 3.11 or later. From the repository root:

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d_adaptive.py --config configs/poisson_2d_modulated.json --budgets configs/poisson_2d_fixed_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_adaptive.json --output-dir runs
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS set the variable with export OPENBLAS_NUM_THREADS=1. The checked run used Python 3.14.0 on Windows with NumPy 2.3.4 and SciPy 1.17.1. Use the virtual environment interpreter if appropriate. Expect [180 feasible adaptive fits](../examples/poisson_2d_adaptive_fits.csv), [1,308 decisions and stops](../examples/poisson_2d_adaptive_decisions.csv), a [96-row cap comparison](../examples/poisson_2d_adaptive_summary.csv), and 18 passing tests. Blank adaptive rows in the summary indicate that setup and the first checkpoint could not fit under the caps.

## Controller

Both variants start at rank one with one Jacobi step. The public variant grows the sine basis. The coefficient variant uses leading vectors of the [fixed coefficient-informed basis](COEFFICIENT_PORTS_2D.md), up to six. The local iteration levels are 1, 4, 16, 64 and 128. Jacobi iterates for existing right-hand sides are saved. New interface columns start from zero and are brought to the current iteration level. Unit tests check that the cached work reaches the same result as a fresh solve at the same rank and iteration level.

At a checkpoint let $c_i$ be site $i$'s source estimate and $z=(t,p)$ the broadcast trace and multiplier. Site $i$ computes its local stationarity residual $r_i=A_i c_i+B_i z-d_i$ and the trial change $\Delta c_i=-\mathrm{diag}(A_i)^{-1}r_i$. This is a cheap diagonal approximation used for scoring. The site sends the squared norm of the associated local field change $U_i\Delta c_i$.

For the next band of candidate modes, each site also sends the coefficients of its flux at $c_i+\Delta c_i$, the diagonal conductance in the candidate modes, and their squared interior harmonic lift norms. The coordinator adds the two flux contributions before estimating a trace correction by dividing by the summed conductances. It weights the squared trace correction by one plus the summed interior lift norms squared, with the one counting the shared trace nodes. This estimates the field effect of expanding the port without revealing every interface residual. Conductance and lift cross terms, later modes and the trace stationarity equation are outside this proxy. The two scores are estimates of possible field change. They do not certify global error or guarantee a decrease.

When both next actions can fit after a probe, the controller chooses the higher score per fraction of remaining bytes and modeled local products. The two budget fractions are added with equal weight. If it cannot afford the probe and both actions, it uses the cheaper next action by the same cost rule. If only one action is affordable it takes that action without probing. It stops when neither action fits, both proxies are below the declared threshold, or it has reached its limits. The controller receives no pooled coefficients, simulation truth or test errors. Those are used after each run for evaluation.

## Equal caps and setup accounting

The experiment crosses six encoded byte caps with local work caps of 180,000 and 700,000 modeled products per fit. It evaluates one fit and five fits of the same PDE. The [adaptive config](../configs/poisson_2d_adaptive.json) records these settings. For reuse, each method first reserves its setup cost and divides the remaining caps equally among fits. The five-fit rows sum the costs across the five paired seeds. The single-fit rows average cost across the five independent single-fit scenarios. Error columns are medians over the same five seeds.

- **Fixed controls.** Public low sine and source-informed ports, the full binary64 and binary32 interfaces, and coefficient-informed ports at the tested ranks. Each uses one online exchange per fit. The reported fixed references pick the best observed median error under each pair of caps. The first set allows Jacobi only. The second also permits direct local elimination. These selections are retrospective comparisons over the tested grid.
- **Setup.** Public bases are agreed in advance with zero measured setup traffic. Fixed coefficient bases pay their rank-specific setup. The adaptive coefficient method pays **7,728 bytes** to send all six basis vectors before fitting, even when it stops at a lower rank. Mode assembly used in setup consumes modeled local products from the same cap. The common regional response preparation is shared. The coordinator Cholesky solve and SVD are outside the local work cap, as are the coordinator's online dense solves.
- **Online bytes.** Each adaptive checkpoint pays for the control message to each site, its complete reduced Schur upload, and the reply. Each probe pays for a request and a reply from each site. The two uint16 control values take four bytes per site. A probe over $h$ candidate directions returns one scalar plus three vectors of length $h$ per site in binary64. Thus a one-mode probe costs 72 bytes including its requests. Traffic is charged from serialized lengths. Network framing and transport are outside all runs.
- **Modeled local products.** The count charges projected Schur assembly, Jacobi columns advanced, local recovery and probe matrix products, with a dense arithmetic estimate for direct elimination. The adaptive projection work is charged again at each checkpoint, with cached Jacobi iterations credited. The counter is a scalar-multiplication proxy. It excludes common PDE assembly, I/O, network overhead and offline reconstruction checks. It is neither measured CPU time nor a count of all floating-point operations.

## Results on the variable conductivity case

Both variants acted on the scores: 495 scored decisions advanced local work and 375 added interface modes. All executed fits stayed within both caps. The table shows median relative field error to pooled; percentages refer to this numerical target. The byte cap in the table includes setup and covers the indicated number of fits. The product cap is stated per fit before setup is reserved.

| Fits | Total byte cap | Local product cap per fit | Best fixed Jacobi | Best fixed including direct | Adaptive sine | Adaptive coefficient |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 528 | 180,000 | 0.894% | 0.894% | 4.88% | Setup exceeds cap |
| 5 | 13,440 | 700,000 | 0.0217% | 0.0217% | 2.20% | 0.776% |
| 5 | 27,840 | 700,000 | $9.69\times10^{-8}$ relative | Roundoff | 0.805% | 0.0229% |
| 5 | 46,920 | 700,000 | $9.12\times10^{-8}$ relative | Roundoff | 0.242% | $9.69\times10^{-8}$ relative |

At the 13,440-byte cap the adaptive coefficient controller stops at two modes and 64 steps in all five fits, using 13,048 bytes including setup. Each fit spends 288 bytes on probes plus the cost of repeated solves. The fixed rank-five control uses 13,360 bytes including setup and sends a larger port once. At the 46,920-byte cap adaptation reaches rank six and 128 steps and uses 43,808 bytes. The fixed direct rank-six policy already reaches roundoff at 15,888 bytes over five fits. The six-dimensional source space and three-variable local blocks make the direct fixed policy strong.

The experiment supplies a negative result for this checkpoint policy. It separates local and interface errors, but its decisions and retransmissions consume resources that the fixed policies spend on a wider single exchange or a direct solve. A follow-up can test reuse of already transmitted blocks and a setting where local solves are materially more expensive. Preserve the charged probe and setup counts so any improvement can be attributed to the change.
