# Harder 2D benchmark with more expensive local solves

This benchmark grows the local inverse block from 3 to 192 source coefficients per site. It keeps the two strips and their [variable conductivity profiles](POISSON_2D_MODULATED.md). It compares the same fixed policies with both adaptive upload protocols under common byte and modeled local work caps. The extra local difficulty did not make the current adaptive policy outperform the best fixed controls.

## Reproduce on CPU

Use the [pinned 2D dependencies](../requirements-poisson-2d.txt) and Python 3.11 or later. The checked environment was Windows with Python 3.14.0, NumPy 2.3.4, SciPy 1.17.1 and one BLAS thread. Run from the repository root and use your virtual environment interpreter if applicable.

~~~powershell
python -m pip install -r requirements-poisson-2d.txt
$env:OPENBLAS_NUM_THREADS = '1'
python scripts/poisson_2d.py --config configs/poisson_2d_hard.json --output runs/poisson_2d_hard.csv --refinement-output runs/poisson_2d_hard_refinement.csv
python scripts/poisson_2d_adaptive.py --config configs/poisson_2d_hard.json --budgets configs/poisson_2d_hard_budgets.json --ports configs/poisson_2d_coefficient_ports.json --adaptive configs/poisson_2d_hard_adaptive.json --reuse-interface-blocks --output-stem poisson_2d_hard_adaptive --output-dir runs
python scripts/profile_poisson_2d_local.py --case configs/poisson_2d_modulated.json modulated_noisy --case configs/poisson_2d_hard.json hard_modulated_noisy --repeats 101
python -m unittest discover -s scripts -p "test_*.py"
~~~

On Linux or macOS use export OPENBLAS_NUM_THREADS=1. Expect a passing repository test suite and these checked outputs:

| Output | Contents |
| --- | --- |
| [Reference fits](../examples/poisson_2d_hard.csv) and [refinement](../examples/poisson_2d_hard_refinement.csv) | 15 fits and two forward mesh checks |
| [Adaptive fits](../examples/poisson_2d_hard_adaptive_reuse_fits.csv) and [decisions](../examples/poisson_2d_hard_adaptive_reuse_decisions.csv) | 210 feasible fits and 900 decisions or stops |
| [Summary](../examples/poisson_2d_hard_adaptive_reuse_summary.csv) and [paired comparison](../examples/poisson_2d_hard_adaptive_reuse_comparison.csv) | 120 cap rows and 60 paired comparison rows, 42 of which are feasible |

The profile command prints measured CPU times separately from the deterministic CSVs. Run it without other CPU-intensive commands if comparing timings.

The [local-first rerun](ADAPTIVE_LOCAL_FIRST.md) fixes the widening decision exposed below and compares it under the same caps.

## Why the local solves are harder

The [hard case](../configs/poisson_2d_hard.json) uses a $48\times40$ finite-element mesh with an interface at x-cell 20. Each region uses cosine modes $j=0,\ldots,15$ in the coordinate from its exterior wall toward the interface and sine modes $k=1,\ldots,12$ along the interface. Their tensor products give 192 unknown source coefficients per region. A seeded standard-normal draw is scaled by the site's source scale and divided by $(1+j)^{0.7}\sqrt{k}$. The sites have 350 and 170 interior sensors, respectively. The right region thus has fewer observations than source coefficients, and the positive ridge makes its local inverse block nonsingular. The same fixed sensor positions receive five paired noise realizations. The field at the true source coefficients on a separately assembled $192\times160$ nested grid supplies the synthetic observations and evaluation values.

The pooled fit and full-interface solve agreed on all five noise seeds. The maximum nodal difference was $1.65\times10^{-13}$, and the largest weak flux residual of the full-interface fit was $2.13\times10^{-15}$. The forward difference to the fine reference fell from 0.133% to 0.0266% on doubling both mesh dimensions. The median pooled field error against the fine reference is 1.24%. Its median relative source **coefficient** error is about 157%. Those can coexist because the observations constrain the field better than they identify all individual high-frequency source coefficients.

For seed 11, the condition numbers of the hard local inverse matrices were about $3.08\times10^6$ and $9.05\times10^4$, up from 6.61 and 24.53 in the smaller case. At rank six with 13 right-hand sides, an isolated 101-repeat measurement put the hard per-site Cholesky factor-and-solve at **0.25–0.26 ms**, versus **0.024–0.025 ms** on the small case. Sixteen Jacobi steps rose from **0.074–0.079 ms** to about **0.87 ms** per site. This measures only the local linear algebra after constructing the system and projecting the interface. It excludes PDE preparation, probes, transmissions and coordinator work. The work caps below use operation estimates and the measured times are a separate check.

## Matched budget design

The [budget configs](../configs/poisson_2d_hard_adaptive.json) declare one and five fit scenarios, byte caps of 1,632 through 160,000 per fit, and modeled local multiplication caps of 1.8 million, 6 million and 24 million per fit. The fixed policies are public sine and source-informed bases, coefficient-informed bases, and the complete interface in binary64 and binary32. The [Jacobi schedule](../configs/poisson_2d_hard_budgets.json) uses 1, 4, 16, 64 and 128 steps. The fixed comparison selects the lowest observed median error under each pair of caps, with a Jacobi-only version and a version that also permits direct solves. The direct control uses Cholesky on the positive-definite local block. Its work estimate charges $m(m-1)(m+1)/6$ products for factorization and $m(m-1)$ per right-hand side for the two triangular solves, alongside projection and condensation.

Setup is reserved from each method's total budget before the remainder is divided across fits. The rank-24 coefficient basis advertised to the adaptive method costs **147,264 bytes** in this case. It includes two complete regional reaction-map uploads and two basis downloads. Fixed coefficient bases pay their own rank-specific setup cost. Public bases start with zero measured setup bytes. [Adaptive reuse](ADAPTIVE_INTERFACE_REUSE.md) charges all probes, control packets, changed entries and replies. Local work includes projected matrix operations, Jacobi or Cholesky work, and the adaptive probe work. Common finite-element assembly, transport framing and coordinator computation are outside the work cap.

## Results

Errors below are median relative field differences from the pooled fit over the five seeds. The byte caps are totals across five fits. The work cap is stated per fit before charging setup.

| Total byte cap | Local work cap per fit | Best fixed Jacobi | Best fixed incl. direct | Adaptive sine reuse | Adaptive coefficient reuse |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,160 B | 1.8 million | 37.91% | 37.91% | 66.39% | Setup exceeds cap |
| 150,000 B | 6 million | 18.40% | 0.0521% | 18.40% | 38.14% |
| 320,000 B | 24 million | 9.44% | $3.44\times10^{-13}$ relative | 9.44% | 9.44% |

Under the 8,160-byte cap, adaptive sine reuse sent **3,240 bytes instead of 4,760** with the same error. It widened to three modes at one Jacobi step; the fixed controller used rank one and four steps. At higher work caps the public adaptive controller often stayed at rank one and matched the fixed Jacobi result, with extra probe and checkpoint work. At the 150,000-byte and six-million-product caps, for example, it tied the fixed Jacobi field error and used about **5.47 million modeled products per fit** versus **3.80 million** for the fixed policy. No scored decisions chose an interface expansion on this case. The expansions came from the controller's budget fallbacks.

Across the 42 feasible paired comparisons, upload reuse matched the full-upload controller's error in 40 and worsened it in two. Both losses were for the coefficient basis at the five-fit, 150,000-byte cap. At six million products per fit, the 147,264-byte setup left only 547 online bytes per fit. Reuse made a rank-two update affordable after four local steps, and the run ended there. Full uploads took the rank-one path with 16 local steps and achieved 18.45% instead of 38.14% error. Cheaper interface traffic changed the controller's subsequent decisions. The benchmark points to the local solver and the fallback decision as more consequential than further compression for this case.
