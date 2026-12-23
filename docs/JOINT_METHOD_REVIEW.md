# Full-text comparison of the joint method

Review date: 23 December 2026. Implementation audited: `dbdbcb2` (joint implementation introduced in `b829bf5`). This document supersedes novelty interpretations in the initial [equation comparison](EQUATION_COMPARISON.md). The [30-work matrix](LITERATURE.md) remains the broad survey; the comparison here targets thirteen close full texts, including three additional references. We have not read all thirty works in full or replicated the cited experiments. This is a targeted search, not an exhaustive census of the internet.

## Evidence and access

Full manuscripts were accessed for the thirteen rows below. Review focused on problem formulation, algorithms, relevant theorem assumptions, numerical sections and conclusions, with selected proof checks. It does not imply line-by-line verification of every proof. Page locators refer to PDF page numbers of the linked version, which can differ from final journal pagination. Downloaded manuscripts remain in the private parent `local/literature_fulltext` folder; copyrighted PDFs are not distributed in this repository.

| Reference | Full version inspected | Relevant locators |
| --- | --- | --- |
| Jiang, Feng and Zou, *Overlapping domain decomposition methods for linear inverse problems* (2015, AIMS) | [Author manuscript, arXiv 1309.1809v1](https://arxiv.org/pdf/1309.1809v1); [publication](https://doi.org/10.3934/ipi.2015.9.163) | pp. 3–9, equations 2.1–2.23, algorithms 2.1–2.2; numerical section 5 |
| Deng, Liao and Cai, elliptic source identification (2021, Elsevier JCAM 392, 113441) | [Published full text](https://www.fst.um.edu.mo/personal/wp-content/uploads/2022/01/deng21.pdf#page=1) accessed through the search service's cached PDF text | pp. 2–8, equations 5–14, theorem 3.3 and equations 18–29; pp. 16–18 |
| Smetana, *Static condensation optimal port/interface reduction and error estimation for structural health monitoring* (2020, Springer chapter) | [Author manuscript, arXiv 1808.02946v1](https://arxiv.org/pdf/1808.02946v1); [publication](https://doi.org/10.1007/978-3-030-21013-7_1) | pp. 3–7, equations 3–17; pp. 12–13, equations 28–34 |
| Rey, Rey and Gosselet, separated error bounds (2014, Elsevier CMAME 270, 293–303) | [Author manuscript, arXiv 1312.4505v1](https://arxiv.org/pdf/1312.4505v1); [publication](https://doi.org/10.1016/j.cma.2013.12.001) | pp. 9–13, theorem 1, equations 17 and 21, algorithm 3; numerical examples |
| Buhr and Smetana, *Randomized local model order reduction* (2018, SIAM SISC 40) | [Author manuscript, arXiv 1706.09179v3](https://arxiv.org/pdf/1706.09179v3); [publication](https://doi.org/10.1137/17M1138480) | pp. 5–15, algorithm 1, equation 3.1, propositions 3.2 and 3.7–3.8; pp. 25–27 |
| Song, Wang and Zuazua, FedADMM-InSa (2025, Elsevier Neural Networks 181, 106772) | [Published institutional copy](https://deustoteka.deusto.es/server/api/core/bitstreams/96e8ccac-64e8-4b0a-9db9-6ff4e2e938bc/content); [publication](https://doi.org/10.1016/j.neunet.2024.106772) | pp. 3–6, equations 2.5, 3.6–3.17, theorem 3.3 and remark 3.4; experiments and appendix |
| Dong and Wang, inverse PDE learning (2023, Elsevier JCP 489, 112263) | [Published author copy](https://www.math.purdue.edu/~sdong/PDF/InversePDE_JCP2023.pdf); [publication](https://doi.org/10.1016/j.jcp.2023.112263) | pp. 4–6, equations 1–9; pp. 10–14, equations 21–41; inverse examples |
| Zhang, Liu and Lu, federated SciML | [arXiv 2410.13141v1, 2024](https://arxiv.org/pdf/2410.13141v1); [final IEEE publication, 2025](https://doi.org/10.1109/TNNLS.2025.3580409) | pp. 5–6, equations 1–2, algorithm 1; pp. 11–13, theorem 3.1; PDE/inverse experiments |
| Hu, Basir and Senocak, nonoverlapping PECANN (2025, Elsevier CMAME 436, 117706) | [arXiv 2409.13644v2](https://arxiv.org/pdf/2409.13644v2); [publication](https://doi.org/10.1016/j.cma.2024.117706) | pp. 7–12, equations 3–16; adaptive AL algorithm and inverse/communication experiments |
| Li et al., *Meta Learning of Interface Conditions for Multi-Domain Physics-Informed Neural Networks* (2023, ICML/PMLR 202) | [Published 27-page paper](https://proceedings.mlr.press/v202/li23w/li23w.pdf) | pp. 3–5, equations 3–8, algorithms 1–2; pp. 6–9, experiments/conclusion; appendix B |
| Taddei and Patera, *A localization strategy for data assimilation; application to state estimation and parameter estimation* (2018, SIAM SISC 40, B611–B636) | [27-page author manuscript](https://www.math.u-bordeaux.fr/~ttaddei/data/main_exdom.pdf); [publication](https://doi.org/10.1137/17M1116830) | pp. 5–10, transfer/POD construction; p. 13, equation 19; pp. 19–21, equation 28 |
| Carlberg, Choi and Sargsyan, *Conservative model reduction for finite-volume models* (2018, Elsevier JCP 371, 280–314) | [arXiv 1711.11550v3](https://arxiv.org/pdf/1711.11550v3); [publication](https://doi.org/10.1016/j.jcp.2018.05.019) | pp. 10–18, equations 4.13–4.48; proposition 5.1; nozzle experiments |
| Jiang, Actor, Roberts and Trask, *A Structure-Preserving Domain Decomposition Method for Data-Driven Modeling* (2024, Elsevier Handbook of Numerical Analysis chapter) | [arXiv 2406.05571](https://arxiv.org/pdf/2406.05571); [publication](https://doi.org/10.1016/bs.hna.2024.05.011) | pp. 8–17, equations 4.1–4.40, theorem 4.6 and lemma 4.8; section 5 |

The IEEE manuscript has three authors; the final publication adds Weng. We compare the inspected manuscript's equations, without assuming identical final numbering. The closely related Olson–Won–Tu two-level PECANN paper, CMAME 448 (2026), 118437, remains [publisher-abstract evidence](https://doi.org/10.1016/j.cma.2025.118437): full-text access attempts failed. It cannot yet support an equation-level exclusion of competing methods. This unresolved comparator limits any uniqueness claim.

## Our equations, with implementation correspondence

The following derivation is our notation. Comparisons below normalize other authors' notation and do not assert that their variables or assumptions are identical.

**J1: inverse problem.** Conductivity is known. The unknown heat source is represented by $f_i=\Psi_i c_i$. Local finite-element elimination gives

$$u_i=U_i c_i+H_i t,\quad y_i\approx D_i c_i+E_i t,\quad D_i=M_iU_i,\ E_i=M_iH_i.$$

Here $M_i$ samples sensors and $t$ is the shared interface temperature. The physical interface reactions are $F_i c_i+G_i t$.

**J2: objective and conservation.** With $G=\sum_iG_i$,

$$\min_{c,t}\ \frac12\sum_i\bigl(\|D_i c_i+E_i t-y_i\|^2+\alpha\|c_i\|^2\bigr),\qquad \sum_i F_i c_i+Gt=0.$$

This is regularized inverse source identification with full discrete weak flux balance, not identification of an unknown conductivity law. See `local_system` in [poisson_2d.py](../scripts/poisson_2d.py).

**J3: ordinary KKT equations.** Define

$$A_i=D_i^TD_i+\alpha I,\quad B_i=[D_i^TE_i,\ F_i^T],\quad d_i=D_i^Ty_i,$$
$$C_i=\begin{bmatrix}E_i^TE_i&G_i^T\\G_i&0\end{bmatrix},\qquad e_i=\begin{bmatrix}E_i^Ty_i\\0\end{bmatrix},\qquad z=(t,p).$$

Then $A_i c_i+B_i z=d_i$ and $\sum_i(B_i^Tc_i+C_i z-e_i)=0$. The multiplier $p$ enforces the second row, physical flux balance.

**J4: data-conditioned reduced source space.** Let $V_r$ contain selected interface directions. Cached PCG approximately solves columns of

$$A_i^{-1}[B_i\operatorname{diag}(V_r,V_r),\ d_i].$$

An SVD constructs $W_i$ from those responses, retaining singular values above $10^{-12}\sigma_{\max}$. We optimize free coefficients $c_i=W_i a_i$. Width $k_i\leq\min(m,2r+1)$. The joint solver keeps the full $q$-dimensional trace and multiplier throughout; rank $r$ controls source-response generation. See `JointState.advance_joint` and `source_packet` in [poisson_2d_joint.py](../scripts/poisson_2d_joint.py).

**J5: factor exchange and Schur solve.** For $W_i^TA_iW_i=L_iL_i^T$, send

$$P_i=L_i^{-1}W_i^TB_i,\qquad h_i=L_i^{-1}W_i^Td_i.$$

The coordinator solves

$$\left[\sum_i(C_i-P_i^TP_i)\right]z=\sum_i(e_i-P_i^Th_i),\qquad c_i=W_iL_i^{-T}(h_i-P_i z).$$

These are standard Galerkin reduction and block Gaussian elimination. Source projection is approximate; the reduced optimization is solved to numerical accuracy. `coordinate` assembles a dense $2q\times2q$ matrix, currently $78\times78$. This relaxes the original hypothesis excluding assembled dense global interface operators.

**J6: what exact balance guarantees.** With $\alpha>0$ and invertible $G$ under the present exterior Dirichlet conditions, any reduced sources admit the trace $t=-G^{-1}\sum_iF_iW_i a_i$. Ridge makes the objective strictly convex on the feasible primal directions. Thus there is a unique reduced primal minimizer. This elementary argument is not a new theorem. At that minimizer full flux and trace stationarity vanish and $W_i^Tr_i=0$, where $r_i=A_ic_i+B_iz-d_i$. Full source residual $r_i$ need not vanish. Flux alone cannot certify accurate reconstruction.

**J7: the current heuristic.** A site probes the diagonal correction $\delta c_i=\operatorname{diag}(A_i)^{-1}r_i$. Its local score is based on $\sum_i\|U_i\delta c_i\|^2$. For new directions $v_j$, the port score uses

$$\widehat g=\sum_i\{F_i(c_i-\delta c_i)+G_i t\},\qquad
s_j=v_j^TGv_j,\qquad
\text{port}=\left\|\left(\frac{v_j^T\widehat g}{s_j}\sqrt{1+w_j}\right)_j\right\|,$$

where $w_j$ is the summed squared interior harmonic-lift norm. At a joint feasible checkpoint, $\widehat g=-\sum_iF_i\delta c_i$. It measures imbalance predicted after a tentative source correction; it is not the actual flux defect, which is already zero. The local-first guard prefers local work when its score dominates; otherwise it compares scores divided by fractions of remaining byte and work budgets. This proxy has no inverse-error or action-ranking certificate. See `probe`, `probe_scores` and `choose_local_first` in [poisson_2d_adaptive.py](../scripts/poisson_2d_adaptive.py).

**J8: paid messages and limits.** A joint checkpoint costs

$$\sum_i\left[4+2+8\{k_i(2q+1)+q\}+16q\right]\ \text{bytes}.$$

Setup and probes are also charged. PCG columns persist, but refreshed whitened factors are uploaded at every checkpoint. Common finite-element preparation, coordinator arithmetic and network framing are excluded from the current model. These exclusions prevent an end-to-end efficiency claim. Work is aggregate across sites; independently heterogeneous site budgets have not been tested. See the full cost formula and numerical evidence in [JOINT_PCG_2D.md](JOINT_PCG_2D.md).

## Equation-by-equation precedents

Each comparison identifies the mathematical overlap, the remaining difference and the consequence for our claims. Reported paper outcomes are the authors' evidence, not reproductions here.

| Full-text comparator | Equations mapped to J1–J8 | Finding and consequence |
| --- | --- | --- |
| Jiang–Feng–Zou | Equations 2.2–2.6 minimize $\|U(f)-z^\delta\|^2+\beta\|f\|^2$ (J1–J2). Their local surrogate is $J_s=J+A\|f_i-a\|^2-\|U(f_i-a)\|^2$ (2.8–2.9); 2.19 gives a local source update and algorithms 2.1–2.2 update artificial-boundary data. | Source and boundary iteration already coexist. They use overlapping subdomains and surrogate solves; ours uses nonoverlapping reduced KKT factors. Their noisy inverse examples support decomposition feasibility, not our paid action rule. Generic distributed source recovery is established. |
| Deng–Liao–Cai | Equations 5–7 form the state/adjoint/source KKT system (J2–J3); 13–14 use regional inverse systems and restricted additive Schwarz. Theorem 3.3, equation 18, bounds source error by artificial-boundary state-trace error, with constants depending on regularization and coefficients. Equations 28–29 add noise and consistency conditions. | An inverse-aware boundary-error estimate already exists. We cannot claim the first connection between interface approximation and inverse error. Their large parallel experiments concern preconditioned inverse solves; our remaining question concerns affordable action information under both caps. |
| Smetana | Equations 4–7 eliminate interiors and project interface equations (J3–J5); 11–17 construct transfer-eigenvector ports. Equations 28–31 distinguish reduced and full flux continuity. Equations 32–34 estimate forward energy error using the conservative flux jump. | Informative material-dependent ports, missing-flux diagnostics and enrichment are established. Our source-response space also depends on sensors and data; that change requires evidence beyond relabeling port reduction. Their forward certificates do not automatically certify our noisy source inverse fit. |
| Rey–Rey–Gosselet | Theorem 1, equation 17, separates algebraic error $\sqrt{r^Tz}$ from a constitutive-relation discretization estimator. Lemma 2, equation 21, identifies an interface-solver error norm. Algorithm 3 stops iterations when algebraic error is sufficiently smaller than estimated discretization error (J7). | Error balancing and avoiding local oversolving are old principles. Forward mechanics examples demonstrate savings. A new rule must address unknown sources and observation conditioning at an explicitly charged cost; merely comparing two residuals is insufficient. |
| Buhr–Smetana | Algorithm 1 enriches the range of a harmonic transfer operator by random boundary responses. Equation 3.1 estimates $\|(I-P)T\|$ with probabilistic test vectors; propositions 3.7–3.8 control failure probability and effectivity (J4/J7). | Adaptive local reduction with stopping estimates already exists, including setup cost motivation. Their examples include high-conductivity channels. Our sensor-conditioned PCG responses differ from randomized forward ranges, but currently have weaker error certification. A randomized control belongs in a future basis study. |
| FedADMM-InSa | Equation 2.5 is consensus optimization, $u_i=z$. Equation 3.6 defines local stationarity residual; 3.7–3.8 impose an inexact solve criterion. Equations 3.14–3.17 balance residuals and adapt penalties (J7). | Adaptive local accuracy is established. Consensus equality differs from physical interface coupling. Theorem 3.3 covers fixed-penalty FedADMM-In under full participation, smoothness and strong convexity. The adaptive-penalty extension and modified criterion have empirical support; the same general convergence guarantee must not be attributed to them. |
| Dong–Wang | Equation 4 represents local fields with fixed random features; 5/9 couple subdomains. Equations 21–25 eliminate physical coefficients and 37–41 eliminate representation coefficients through pseudoinverses and variable projection (J1/J3/J5). | Joint inverse estimation and block elimination are established. Their nonlinear/parameter examples differ from our linear source inverse problem. Their generic derivative continuity should not be copied across a discontinuous conductivity interface; our weak flux uses conductivity-weighted reactions. No paid local-versus-message allocation follows from this distinction. |
| Federated SciML | The pooled neural objective is a sample-weighted sum of site losses; equations 1–2 exchange model updates via FedAvg/FedOPT rather than physical traces. Theorem 3.1 bounds weight divergence under its stated bounded-gradient/full-participation assumptions (J1/J7 context). | Regional inverse PDE learning already exists. Their experiments include inverse PDEs. Our interface geometry is shared and our field parametrization is currently linear, so this is a future neural comparator rather than a directly identical numerical method. Weight divergence is not our inverse field-error certificate. |
| PECANN | Equations 3–7 exchange values, normal and tangential derivatives. Equation 8 minimizes interface mismatch with physics/boundary/data constraints. Equations 13–16 use a separated interface loss and augmented Lagrangian; minimum local epochs delay exchange (J2/J7). | Learned transmission conditions, constrained regional inverse learning and delayed communication already exist. Our exact reduced quadratic flux constraint and explicit packet caps differ from its neural optimization, but do not establish novelty of conservation or adaptive cadence. Its inverse and scaling experiments set a stronger future baseline requirement. |
| METALIC | Equations 3–6 model a reward with a context/action GP; algorithm 1 selects $a=\arg\max_a[\mu+\sqrt{c_t}\sigma]$ and learns from negative solution error. Algorithm 2 uses two stage-specific models (J7). | Learned interface action selection already exists. Theorem 3.1 concerns a compact context domain, finite action set and GP/noise reward model; it does not certify our capped inverse controller. Four PDE-family experiments use reference-aware rewards during learning. Our available-action and paid-information question requires more than adding a bandit. |
| Taddei–Patera (additional) | Transfer/POD spaces appear in equations 1–8; equation 19 imposes observation consistency with a background-space correction. Equation 28 jointly minimizes sensor mismatch over an unknown physical parameter $\mu$ and reduced boundary coefficients $z$, with $g_N=\sum_nz_n\zeta_n$ (J1/J2/J4). | Joint physical-parameter and reduced-boundary inference already exists. Waveguide examples and setup-time reporting make this a close inverse-reduction precedent. Our distributed source spaces and paid action choice remain the relevant differences. Simultaneous source/interface fitting alone cannot carry the claim. |
| Carlberg–Choi–Sargsyan (additional) | Equations 4.20–4.23 constrain reduced residual minimization by conservation and produce a saddle-point KKT system. Equations 4.43–4.48 give conservative LSPG and its SQP system. Proposition 5.1 gives a constraint-rank feasibility condition (J2–J6). | Conservation-constrained reduced optimization is established; nozzle experiments compare error and runtime. Their forward time-dependent objective differs from our sensor inverse objective. Our free full trace and invertible $G$ preserve feasibility for any source basis, an ordinary consequence of our trial space rather than a new conservation principle. |
| Structure-preserving DDM (additional) | Equations 4.3–4.6 impose common traces and weak flux balance; 4.11/4.19 couple local maps through a mortar. Theorem 4.6 and lemma 4.8 bound errors by mortar size, local discretization and local-model error, schematically $Cn(H+h+\delta)$ (J1/J2/J7). | Learned local maps, conservative global coupling and combined local/interface error analysis already coexist. The theorem retains dependence on subdomain count; count-independent behavior is numerical evidence. Their unknown constitutive-model learning differs from our known-conductivity source inference. Generic physics-preserving interface learning is not our gap. |

## Exact remaining gap and verdict

**We have not established that the present algorithm is a new research method.** J1–J6 are standard ingredients in a documented combination. J7 is a heuristic whose advantage remains unestablished. J8 provides reproducible accounting under a limited model. A different title or the absence of an identical paper does not prove originality.

The defensible candidate question is:

> For noisy inverse source estimation with regional sensor access, known shared interface geometry, full discrete conservation and declared coordinator access, can inexpensive locally available information correctly rank additional local solves against additional source-response directions, so that reconstruction improves at matched total communication and computation costs after setup and probes?

This is a research hypothesis, not an established absence in the literature. METALIC already learns interface choices; using a learned action selector alone would also be insufficient. Deng already analyzes inverse boundary errors; Rey already balances solver and approximation errors; Smetana/Buhr already enrich informative spaces; Taddei already couples inverse parameters and boundary coordinates; Carlberg already constrains reduced optimization by conservation. A contribution must exceed their immediate composition, with new actionable information or a demonstrable limitation under clearly stated assumptions.

| Claim | Present status | Evidence required |
| --- | --- | --- |
| Correct conservative reduced inverse solver | Demonstrated on current synthetic task | Preserve checks as task distribution changes |
| New principle of joint fitting or conservation | Excluded as a standalone claim by the precedents above | Do not pursue this claim |
| Controller identifies the better affordable action | [Subsequent development diagnostic](JOINT_ACTION_DIAGNOSTIC.md): best immediate choice in 160/160 two-action decisions, but stops miss 60 helpful available expansions | Fix and evaluate stopping separately; test independent tasks and full-trajectory costs |
| Controller beats strong fixed methods at matched caps | Unsupported: joint adaptive ties fixed joint in 4/21 feasible comparisons, trails in 17/21; trails best earlier balanced fixed in 21/21 | Validation-selected controls, independent task tests and paired uncertainty |
| Works across heterogeneous sites and real applications | Not established | Sitewise resource tests, more regions and application measurements |
| Meets original no-full-operator information model | Current joint implementation does not | Revise the model explicitly or change the algorithm |

The representative five-fit experiment gives 4.72% field-to-pooled error for adaptive joint PCG at 110,460 bytes, while corrected fixed Cholesky gives 0.03497% at 46,600 bytes under the same caps. These are one physical task with five noise realizations, not five independent tasks. Flux feasibility is achieved; competitive allocation is not.

## Next decision, before adding a new controller

Run a development diagnostic that forks each visited checkpoint into the next local-work and next-direction action. Replay exactly the cached state, charge each prospective action and the controller probe under the original caps, and measure the actual change in field error to pooled and to physical reference. Also record objective change, full source stationarity and full flux. Reference-aware branch comparisons are offline diagnostics; they are unavailable to a deployable controller and their extra computation must not be presented as controller performance.

Separate three failures: the proxy chooses the wrong available action; neither one-step action helps; or the action set itself cannot reach a competitive source space. These suggest different follow-up work. Freeze a subsequent hypothesis before running independent held-out physical tasks. A negative result may justify a narrowly stated failure analysis; it does not itself constitute a publishable contribution. Follow the [achievement criteria](PAPER_SCOPE.md) before making a positive claim. Acceptance and worldwide uniqueness cannot be guaranteed.
