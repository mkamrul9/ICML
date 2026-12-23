# Data used so far and later training

The current experiments use generated PDE data. Each configuration specifies a physical problem, known conductivity, source family, sensor locations and measurement noise. The inverse solvers fit the source coefficients to those regional sensor observations. The repository configurations and pinned numerical environment reproduce the observations on demand.

## Current hard 2D case

| Item | Definition |
| --- | --- |
| PDE | Steady diffusion with a known, positive conductivity varying along the interface |
| Reconstruction grid | 48 by 40 elements, split after 20 elements in the horizontal direction |
| Physical reference | Forward solution on a nested 192 by 160 element grid, sampled at the reconstruction nodes |
| Source space | 16 horizontal modes times 12 vertical modes, giving 192 unknown source coefficients per site |
| Source generation | Seed 770, with mode-dependent decay and regional scales 1.0 and 1.4 |
| Sensor locations | Seed 97, sampling 350 distinct interior locations in the left region and 170 in the right region |
| Sensor values | Reference field at those nodes plus Gaussian measurement noise |
| Noise standard deviations | 0.00005 on the left and 0.00015 on the right |
| Paired noise seeds | 11, 23, 37, 41 and 53 |
| Source regularization | Ridge coefficient $10^{-8}$ |

The complete settings are in [the hard-case configuration](../configs/poisson_2d_hard.json). Source generation, the fine-grid reference and sensor sampling are implemented in [the 2D solver](../scripts/poisson_2d.py).

The five seeds repeat measurement noise on the same physical source and sensor placement. They measure sensitivity to noise within one task. Evidence about generalization across different PDE instances requires additional tasks.

Regional fits use their own sensor values. The pooled reference combines all sensor observations for evaluation. The fine reference and known sources are used to assess reconstruction error. The current fixed-policy summaries choose the best feasible candidates retrospectively using evaluation errors. These experiments are development comparisons, and a held-out tuning protocol remains a milestone.

## Later training experiments

The planned neural stage starts with local fixed-feature models and then evaluates PINNs if the numerical comparison supports that step. Each site will train from its regional sensor observations and PDE collocation points. Interface values, fluxes and permitted derived summaries provide the coupling. The same numerical PDE cases can supply controlled training data and physical references.

Before claiming generalization, define development, validation and test task sets. Use development cases for implementation, validation cases for choosing controller thresholds and fixed-policy settings, and test cases for the final comparison. Separate task seeds and vary sources, sensor layouts, noise, conductivity and eventually geometry. Reserve evaluation sensor locations from training and keep pooled solutions and true source coefficients out of controller decisions.

A public scientific benchmark or measured dataset can be added once its PDE, unknown quantities, regional partition and data access match the research question. A specific external dataset has yet to be selected. Record its version, license, download procedure, preprocessing and fixed split in this file when selected.

All experiments to date run locally on CPU. Kaggle is an optional GPU execution environment for later neural training. Dataset choice and training hardware are independent decisions.
