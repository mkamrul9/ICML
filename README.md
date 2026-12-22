# Communication budgets for federated PDE reconstruction

This project studies how sites with regional measurements can reconstruct one physical field while keeping the measurements at their source. The initial question is whether a site should spend its next unit of work on a more accurate local solve or on communicating a more accurate interface update. The proposed setting is elliptic source recovery across regions with different material properties and sensor coverage.

The project has reproducible numerical references for 1D inverse Poisson. It also includes a literature review, a comparison of the closest equations and a two-strip interface encoding diagnostic. The proposed allocation method and neural experiments are future work.

| Start here | What it answers |
| --- | --- |
| [Literature review](docs/LITERATURE.md) | Which ideas already exist, which papers are closest, and how the search was done |
| [Equation comparison](docs/EQUATION_COMPARISON.md) | Which claims overlap prior work and why the remaining hypothesis warrants a prototype |
| [Problem and gap](docs/RESEARCH_GAP.md) | Who holds what, the proposed contribution, and which findings would rule it out |
| [Roadmap](docs/ROADMAP.md) | The sequence of work, expected outputs, decision criteria, and venue timing |
| [Poisson baselines](docs/POISSON_BASELINES.md) | The pooled, full-interface and local solvers, their equations and verified results |
| [Reproduction guide](docs/REPRODUCIBILITY.md) | How to run the diagnostic, interpret its output, and log later experiments |

## Run the numerical diagnostic

From this directory, run the following with Python 3.11 or later. The standard library is sufficient.

```sh
python scripts/interface_diagnostic.py --config configs/interface_diagnostic.json --output runs/interface_diagnostic.csv
python scripts/poisson_1d.py --config configs/poisson_1d.json --output runs/poisson_1d.csv
python -m unittest discover -s scripts -p "test_*.py"
```

The [checked example](examples/interface_diagnostic.csv) records the expected results to the printed precision. The [reproduction guide](docs/REPRODUCIBILITY.md) explains the formula, payload model and scope of the findings.

## Collaborating

The contents of this directory are the intended GitHub repository. Use this directory as the repository root. The parent project directory's `local/` folder is available for scratch files and private materials. The repository ignore rules cover transient run output, environments, model weights and common secret files. Review the staged file list when adding new material.

Add each research decision to [the roadmap](docs/ROADMAP.md) or the relevant protocol with the evidence that led to it. Commit experiment definitions before running the final evaluation, archive the corresponding run manifests, and record the commit and configuration for each reported result. Establish ownership and a license with the authors before public release, and follow the venue's instructions for anonymized supplementary material if submitting.

For the first GitHub upload, create an empty repository in the team's chosen account or organization. From this directory, connect it and push the local `main` branch:

```sh
git remote add origin https://github.com/YOUR-ORG/YOUR-REPOSITORY.git
git push -u origin main
```
