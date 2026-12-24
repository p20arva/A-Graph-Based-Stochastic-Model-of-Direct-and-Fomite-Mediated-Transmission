# A Graph-Based Stochastic Model of Direct and Fomite-Mediated Transmission

Simulation code, analysis scripts and experiment outputs. Everything refers to **`graph_inf_v16.1.py`**.

## Contents

| Path | Content |
|---|---|
| `graph_inf_v16.1.py` | The model, the cleaning-schedule search and all outputs. Its defaults are the *reference* configuration of the sensitivity analysis. |
| `manuscript-submission-F/results/primary/batch_1` ... `batch_5` | Primary analysis: five batches, 10 runs per schedule, complete outputs |
| `manuscript-submission-F/results/sensitivity/<case>` | Sensitivity analysis: six configurations, 1000 runs per schedule. Summaries as plain files; every output file of the experiment is in `full_output.zip`. |
| `manuscript-submission-F/analysis` | `collect.py` -> `stats.py` -> `figs.py`: pooled statistics and figures of the primary analysis |
| `manuscript-submission-F/supporting_material` | Summary of all sensitivity searches and helper scripts |

Every experiment folder holds its `configuration.txt`, `seed.txt`, `search_summary.csv` and `report.txt`.

## Configurations and seeds

| Case (`runcase.py`) | p_direct | p_touch | p_transmit | p_ss | p_so | Runs | Base seed |
|---|---|---|---|---|---|---|---|
| `primary_1` | 0.015 | 0.30 | 0.20 | 0.10 | 0.30 | 10 | 7756992694995773642 |
| `primary_2` | 0.015 | 0.30 | 0.20 | 0.10 | 0.30 | 10 | 3565143919005289222 |
| `primary_3` | 0.015 | 0.30 | 0.20 | 0.10 | 0.30 | 10 | 8990641416142440216 |
| `primary_4` | 0.015 | 0.30 | 0.20 | 0.10 | 0.30 | 10 | 5865525741096261758 |
| `primary_5` | 0.015 | 0.30 | 0.20 | 0.10 | 0.30 | 10 | 4543267125419756560 |
| `sa_reference` | 0.012 | 0.50 | 0.05 | 0.10 | 0.25 | 1000 | 7376067750140328690 |
| `sa_2x_p_direct` | **0.024** | 0.50 | 0.05 | 0.10 | 0.25 | 1000 | 1227741677178305165 |
| `sa_2x_p_touch` | 0.012 | **1.00** | 0.05 | 0.10 | 0.25 | 1000 | 6750102009009401270 |
| `sa_2x_p_transmit` | 0.012 | 0.50 | **0.10** | 0.10 | 0.25 | 1000 | 8914549534583896569 |
| `sa_2x_p_ss` | 0.012 | 0.50 | 0.05 | **0.20** | 0.25 | 1000 | 3282625613529610712 |
| `sa_2x_p_so` | 0.012 | 0.50 | 0.05 | 0.10 | **0.50** | 1000 | 3045504031510888733 |

## Reproduce

```
pip install -r requirements.txt
python manuscript-submission-F/supporting_material/scripts/runcase.py               # list the cases
python manuscript-submission-F/supporting_material/scripts/runcase.py primary_1     # run one; output in results/

cd manuscript-submission-F/analysis
python collect.py
python stats.py
python figs.py
```

## v16 and v16.1

The model and its mathematics are the same. The versions differ only in the default parameters and number of
runs, the output folder name, the time stamps and the legend controls of the plots. The five primary batches
were first run with v16; the outputs here come from re-running them with v16.1 and the same seeds, and all
their CSV files are identical to the original ones.
