# A Graph-Based Stochastic Model of Direct and Fomite-Mediated Transmission

Simulation code, analysis scripts and experiment outputs. Everything refers to **`graph_inf_v16.1.py`**.

## Contents

| Path | Content |
|---|---|
| `graph_inf_v16.1.py` | The model, the cleaning-schedule search and all outputs. Its defaults are the *reference* configuration of the sensitivity analysis. |
| `Auxiliary_Files/results/<case>` | Sensitivity analysis: six configurations, 1000 runs per schedule. Summaries as plain files; every output file of the experiment is in `full_output.zip`. |
| `Auxiliary_Files/analysis` | `collect.py` -> `stats.py` -> `figs.py`: statistics and figures of the reference experiment |
| `Auxiliary_Files/supporting_material` | Summary of all sensitivity searches and helper scripts |

Every experiment folder holds its `configuration.txt`, `seed.txt`, `search_summary.csv` and `report.txt`.

## Configurations and seeds

| Case (`runcase.py`) | p_direct | p_touch | p_transmit | p_ss | p_so | Runs | Base seed |
|---|---|---|---|---|---|---|---|
| `sa_reference` | 0.012 | 0.50 | 0.05 | 0.10 | 0.25 | 1000 | 7376067750140328690 |
| `sa_2x_p_direct` | **0.024** | 0.50 | 0.05 | 0.10 | 0.25 | 1000 | 1227741677178305165 |
| `sa_2x_p_touch` | 0.012 | **1.00** | 0.05 | 0.10 | 0.25 | 1000 | 6750102009009401270 |
| `sa_2x_p_transmit` | 0.012 | 0.50 | **0.10** | 0.10 | 0.25 | 1000 | 8914549534583896569 |
| `sa_2x_p_ss` | 0.012 | 0.50 | 0.05 | **0.20** | 0.25 | 1000 | 3282625613529610712 |
| `sa_2x_p_so` | 0.012 | 0.50 | 0.05 | 0.10 | **0.50** | 1000 | 3045504031510888733 |

## Reproduce

```
pip install -r requirements.txt
python Auxiliary_Files/supporting_material/scripts/runcase.py               # list the cases
python Auxiliary_Files/supporting_material/scripts/runcase.py sa_2x_p_ss    # run one; output in results/

cd Auxiliary_Files/analysis
python collect.py
python stats.py
python figs.py
```
