# Python–EMME Multimodal Modeling

This project integrates Python mode choice with OpenPaths EMME network assignment using the Winnipeg demonstration and teaching network. It covers network reconstruction, baseline assignment analysis, and automated scenario evaluation through the EMME Python API.

## Project Overview

[Download the three-page technical portfolio (PDF)](docs/Vahed_Barzegari_Python_EMME_Portfolio_Final.pdf?raw=true)

[![Page 1. Winnipeg’s multimodal network, with road congestion and transit passenger flows](docs/images/portfolio-page-01.png)](docs/images/portfolio-page-01.png)

Basemap credits [© MapTiler](https://www.maptiler.com/copyright/) and [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

[![Page 2. Python–EMME workflow, mode choice model, and supply–demand convergence](docs/images/portfolio-page-02.png)](docs/images/portfolio-page-02.png)

[![Page 3. Targeted transit frequency evaluation and the ridership–service trade-off](docs/images/portfolio-page-03.png)](docs/images/portfolio-page-03.png)

## Modeling framework

For each origin–destination (OD) pair, total person-trip demand is fixed. An aggregate binary Logit model uses the difference between transit generalized impedance and auto travel time, along with zonal car ownership, parking, housing, and employment. Origin occupancy converts predicted auto person trips to vehicle demand. Intrazonal demand is held fixed.

SOLA assigns auto vehicles with scheduled buses included as background traffic. Extended Transit Assignment uses the resulting congested road times for applicable bus segments. Python reads the new OD skims, updates mode shares, and repeats the assignments until the transit OD demand residual meets the convergence criterion.

```mermaid
flowchart LR
    subgraph Python
        OD["Fixed OD person trips"] --> Logit["Binary Logit mode choice"]
        Logit --> Check["Check OD demand convergence"]
        Check -->|Update| Auto["Auto vehicle demand"]
        Check -->|Update| Transit["Transit passenger demand"]
    end
    subgraph EMME["OpenPaths EMME"]
        SOLA["SOLA traffic assignment"] -->|Congested road times| ETA["Extended Transit Assignment"]
        SOLA -->|Auto time| Skims["Updated OD skims"]
        ETA -->|Transit impedance| Skims
    end
    Auto --> SOLA
    Transit --> ETA
    Skims --> Logit
    Check -->|Converged| Export["Export network and OD results"]
```

## Policy evaluation

The five candidate routes are screened by baseline boardings. Each trial raises the frequency of both directions of one route by approximately 20% and is compared with the same unchanged-service control. The workflow ranks alternatives and identifies Pareto-efficient routes across six objectives covering transit journeys, auto vehicle trips, SOLA vehicle-hours, transit generalized impedance, and two benefits per added bus-kilometre. Transit impedance and elapsed-time savings use fixed control OD weights.

In this teaching case, Route 37 led on all four absolute-benefit objectives and Route 10 led on both efficiency objectives. Route 10 achieved about 92% of Route 37’s added transit journeys with about 21% less added service distance. Existing boardings describe how much a route is used. The policy outcomes describe how the network responds to an increment in service.

## Repository structure

| File or group | Purpose |
| --- | --- |
| [Network exploration](Notebooks/01_Network_Exploration.ipynb) | Parse network and demand transactions and reconcile transit itineraries with an EMME export |
| [Baseline assignment analysis](Notebooks/02_Baseline_Assignment_Analysis.ipynb) | Analyze link and segment results, validate travel times, and prepare the OD estimation dataset |
| [Mode choice](Notebooks/03_Mode_Choice_Model.ipynb) | Estimate and compare Logit specifications, assess grouped holdouts, and export the selected model |
| [Scripts](Scripts/) | Prepare working scenarios and matrices, exchange data with EMME, solve the coupled model, extract results, and evaluate route policies |
| [Assignment templates](Scripts/Specifications/) | SOLA, Extended Transit Assignment, and transit skim extraction settings. Scripts fill the matrix bindings at runtime |

## Requirements and usage

The notebooks use Jupyter, NumPy, pandas, Matplotlib, NetworkX, and SciPy. Run them in order from the repository root or from `Notebooks/`. Set `PYTHON_EMME_PROJECT_DIR` to use a separate local folder for inputs and outputs.

1. Supply the teaching transactions in `Database/`. Notebook 01 uses the mode, vehicle, node/link, line, turn, function, OD and zonal transactions, along with link and segment attributes and `taz_data.csv`. Export the reference transit lines with first and hidden segment data to `EMME_Exports/transit_lines_1000.txt`.
2. Provide the fixed-demand EMME exports under `Results/Baseline_Exports/`. Notebook 02 reads `base_auto_link_results.csv`, `base_transit_segment_results.csv`, `extra_links_1000.csv`, `extra_segments_1000.csv`, and labeled matrices `mf1.csv`, `mf2.csv`, `mf11.csv`, `mf12.csv`, and `mf21.csv` through `mf28.csv`. Include link capacities and speeds, transit boarding and alighting components, and the transit component skims. Use the same zone system for all files. Notebook 03 writes `final_model.json` and `baseline_mode_choice_od.csv` under `Results/Mode_Choice/` for the coupled model.
3. With a licensed OpenPaths EMME installation, a compatible Python API environment with NumPy and pandas, and an active Desktop project, prepare a working copy of the reference bank. It must contain the reconstructed network, volume-delay functions with speed and capacity bindings, and the reference demand and skim matrices listed in [emme_project.py](Scripts/emme_project.py). Set `EMME_DESKTOP_PORT` if the local Desktop connection uses a different port. Run the scripts below from the repository root. Use the EMME-compatible interpreter for scenario preparation, coupled assignment, and policy trials. The candidate screen reads CSVs with ordinary Python.

```sh
python Scripts/prepare_coupled_scenario.py
python Scripts/run_coupled_model.py
python Scripts/identify_candidate_routes.py
# Review the directional line groupings in the generated candidate_routes.csv.
python Scripts/run_targeted_frequency_policy.py
```

## Data availability and limitations

The teaching database, EMME project, source transactions, assignment exports, fitted parameters, and derived outputs are excluded. The notebooks require local inputs, and the coupled and policy scripts require access to the corresponding EMME bank.

This is an educational model with static assignment, fixed total OD demand, and capacity-unconstrained transit. Added bus-kilometres assume one hour of in-service operation. The findings illustrate responses within the teaching network.

## Author

Vahed Barzegari, PhD
