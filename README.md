# Detecting Hidden and Irrelevant Objectives in Interactive Multiobjective Optimization

**Can a planner’s choices reveal that an optimiser is solving the wrong problem?**

Imagine a retailer ranking delivery plans by transport cost and number of trips. A planner repeatedly chooses a more expensive plan with the same number of trips. The difference might be how often stores run out of stock. Changing the weights on cost and trips alone cannot explain that choice.

This repository contains the Python implementation and experiments for the [IEEE Transactions on Evolutionary Computation paper](https://doi.org/10.1109/TEVC.2023.3269348) by Seyed Mahdi Shavarani, Manuel López-Ibáñez and Richard Allmendinger. The retail scenario illustrates the research question. The experiments use benchmark problems and simulated decision-makers.

[Try the example](#try-the-example) · [Run an experiment](#run-an-experiment) · [Explore the code](#explore-the-code) · [Read the accepted manuscript](https://pure.manchester.ac.uk/ws/portalfiles/portal/249784759/TEC_SI_Round2.pdf)

## How the method works

A **hidden objective** affects the decision-maker’s preferences but is absent from the current search. An **irrelevant objective** appears in the search even though it has no bearing on those preferences.

The algorithm uses rankings of candidate solutions to assess which measured objectives help explain the choices. It can then revise the objectives used in the next stage of the search. Detection depends on the available candidate measures and the information in the rankings. An unmeasured criterion cannot be recovered by feature selection alone.

```mermaid
flowchart TD
    A[Generate candidate solutions] --> B[Ask the simulated decision-maker to rank a sample]
    B --> C[Learn preferences from the rankings]
    C --> D{Detection enabled?}
    D -->|Yes| E[Assess candidate objectives and update the active set]
    D -->|No| F[Keep the current objectives]
    E --> G[Guide the next stage of the search]
    F --> G
    G -->|More interactions| A
    G -->|Finished| H[Evaluate and save the run]
```

## Try the example

From the repository root, run these commands with Python 3.10 or later. This example uses only the standard library.

```sh
python examples/planner_choices.py
python -m unittest discover -s tests
```

The example changes one attribute at a time and checks whether a simulated planner changes their ranking. It illustrates the two definitions in a controlled setting. The published algorithm uses evolutionary search and learned preferences.

| Plan | Transport cost | Trips | Stockouts | Cost including stockout penalty |
| --- | ---: | ---: | ---: | ---: |
| A | 100 | 4 | 2 | 150 |
| B | 115 | 4 | 0 | 115 |

Each stockout adds 25 units to the planner’s cost. Plan B costs 15 more to transport but saves 50 in penalties. Varying the trip count alone leaves the planner indifferent.

Expected output from the example

```text
Potentially hidden: stockouts
Possibly irrelevant: trips
Planner prefers: B
```

## Run an experiment

Use a separate environment for the original research code. The package versions in [requirements.txt](requirements.txt) target CPython 3.10 on Linux x86-64. Both DTLZ7 commands below were tested with these versions on CPython 3.10.22. The original publication environment may differ. The experiment driver uses the legacy pandas `DataFrame.append` method.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The following configuration is based on the DTLZ7 example in [the experiment driver](bcemoaObjDet_experiments.py). Run it from the repository root. Use distinct experiment IDs to avoid overwriting files.

```sh
python bcemoaObjDet_experiments.py 22526 DTLZ 7 2 3 38 eq10 20 0 0 0 0
python bcemoaObjDet_experiments.py 22527 DTLZ 7 3 3 38 eq10 20 0 0 0 0
```

The first run uses preference learning alone. The second enables objective detection with the same run number. On completion, look for `experiments-22526-.csv` and `experiments-22527-.csv` in the working directory. These commands illustrate a paired comparison. Reproducing the paper’s results requires multiple runs and configurations.

The `identified-<id>-.csv` files track the active objectives and `training_set-<id>-.csv` records the preference data. The example runs can warn that the preferences do not determine a unique ranking. This means more than one ordering is consistent with the comparisons.

### Argument reference

The driver reads **12 positional values** in this order. Do not include flag names.

| Position | Argument | Meaning |
| ---: | --- | --- |
| 1 | `idi` | Integer experiment ID used in output filenames |
| 2 | `problem` | Problem family, e.g. `DTLZ` |
| 3 | `prob_id` | DTLZ number handled by the driver (`1`, `2`, `7`) or the literal `rMNK` for that branch |
| 4 | `mode` | `1` reference, `2` learning only, `3` learning with detection, `4` detection with threshold support |
| 5 | `interactions` | Number of interactions |
| 6 | `run` | Integer run number used to derive random seeds |
| 7 | `eq` | Utility function key, e.g. `eq10` |
| 8 | `M` | Number of objectives. Choose a dimension compatible with the utility function |
| 9–10 | `r`, `k` | Correlation and interaction parameters for rMNK. Supply two zeros for DTLZ |
| 11 | `thre` | Numeric threshold. Use `0` to disable it. Only mode 4 retains a nonzero threshold |
| 12 | `recursive` | Integer switch for recursive feature selection, `0` off or `1` on |

## Explore the code

| File | What to look for |
| --- | --- |
| [bcemoaObjDet_experiments.py](bcemoaObjDet_experiments.py) | Experiment setup, utility functions, seeds and CSV export |
| [bcemoaObjDet.py](bcemoaObjDet.py) | Evolutionary search and objective selection |
| [MachineDM.py](MachineDM.py) and [value_function.py](value_function.py) | Simulated decision-maker and value functions |
| [svmrank.py](svmrank.py) | Learning rankings from preference comparisons |
| [ea_operators.py](ea_operators.py) and [problems.py](problems.py) | Evolutionary operators and benchmark definitions |
| [Hidden_analysis167.py](Hidden_analysis167.py) and [Hidden_analysis.py](Hidden_analysis.py) | Analysis of DTLZ and rMNK experiments respectively. Check input paths and expected result sets before running |

## Citation

S. M. Shavarani, M. López-Ibáñez and R. Allmendinger. “Detecting Hidden and Irrelevant Objectives in Interactive Multiobjective Optimization.” *IEEE Transactions on Evolutionary Computation*, 28(2), 544–557 (2024). [doi:10.1109/TEVC.2023.3269348](https://doi.org/10.1109/TEVC.2023.3269348).
