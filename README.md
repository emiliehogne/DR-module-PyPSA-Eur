# Residential demand response in PyPSA-Eur

This repository contains the code and model configurations used in the specialisation project of Solveig Aarmo, Emilie Lysaker Høgne and Karoline Torø at the Norwegian University of Science and Technology (NTNU).

We add residential demand response (load shifting) to [PyPSA-Eur](https://github.com/PyPSA/pypsa-eur), an open model of the European energy system, and use it to study how flexible household appliances affect the power system today (2025) and in a zero-emission system in 2050.

## Repository structure

| Folder | Contents |
|---|---|
| [`pypsa-eur/`](pypsa-eur) | PyPSA-Eur v2026.09.0 with our demand response module, scenario configurations and data preparation scripts |
| [`toy-model/`](toy-model) | Small 24-hour models used to formulate and compare the load-shifting constraints before they were added to PyPSA-Eur |

The first commit in this repository is the unmodified PyPSA-Eur v2026.09.0. Comparing it with the next commit shows exactly what we changed.

## What we added to PyPSA-Eur

All paths are relative to `pypsa-eur/`.

| File | Purpose |
|---|---|
| `prepare_dr_data.py`, `check_dr_data.py` | Download, process and check the demand response dataset |
| `config_dr.yaml`, `config_dr_mid.yaml`, `config_dr_theoretical.yaml` | Settings for the three participation levels |
| `scripts/build_demand_response_profile.py` | Distributes the regional (NUTS2) potentials to the model's nodes |
| `scripts/add_electricity.py` | Adds demand response to the network (`attach_demand_response`) |
| `data/custom_extra_functionality.py` | Adds the constraints that limit how long load can be shifted |
| `scripts/solve_network.py` | Option to fix capacities from a previously solved network (`solving.options.fix_capacities_from`) |
| `scripts/prepare_network.py` | Deactivates lines and DC links that are built after the planning horizon |
| `config/test/config.dr-*.yaml` | Scenario configurations |
| `config/config.solver-thesis*.yaml` | Solver settings |
| `thesis-tools/build_2050_*.py` | Build the 2050 electricity demand |

### How demand response is modelled

For each node and appliance (or appliance group) we add a bus, two links (load shifted up and load shifted down) and a store that tracks the net shifted load. All shifted load must be recovered within the appliance's maximum shift time. Demand response requires hourly snapshots.

The settings are found under `load: demand_response:` in the configuration. Default shift times and directions:

| Code | Appliance | Shift time (h) | Direction |
|---|---|---|---|
| WM, TD, DW | Washing machine, tumble drier, dish washer | 6 | Both |
| EV | Electric vehicle | 4 | Delay |
| RF, FR | Refrigerator, freezer | 2 | Delay |
| AC | Air conditioning | 2 | Delay |
| CP | Heat circulation pump | 2 | Delay |
| HP | Air-to-air heat pump | 2 | Advance |
| SH, WH | Storage heater, water heater | 12 | Advance |

`activation_cost` is applied to each direction, so the cost per MWh shifted is twice this value.

## Installation

The dependencies are the same as for PyPSA-Eur and are managed with [pixi](https://pixi.sh/latest/):

```bash
cd pypsa-eur
pixi install
```

All commands below must be run from the `pypsa-eur/` folder. The European runs were solved with [Gurobi](https://www.gurobi.com/), which requires a licence. The small Belgian test case uses the open-source solver HiGHS.

## Reproducing the runs

### 1. Prepare the demand response data

This downloads the dataset from Zenodo and writes the processed files to `data/demand_response/`.

```bash
pixi run python prepare_dr_data.py --config config_dr.yaml
pixi run python prepare_dr_data.py --config config_dr_mid.yaml
pixi run python prepare_dr_data.py --config config_dr_theoretical.yaml
```

| Configuration | Participation | Output folder |
|---|---|---|
| `config_dr.yaml` | Low: achievable potential, with the dataset's participation rates | `achievable` |
| `config_dr_mid.yaml` | Mid: halfway between low and high | `participation_mid` |
| `config_dr_theoretical.yaml` | High: theoretical potential, all households participate | `theoretical` |

`check_dr_data.py` checks the result and takes the same `--config` argument.

### 2. Test case (Belgium, 5 nodes)

```bash
pixi run snakemake --cores all results/BE5_w13_base_dr/networks/solved_2025.nc \
  --configfile config/test/config.dr-test.yaml
```

### 3. Europe 2025 (150 nodes)

The configuration files are layered, and later files override earlier ones. The base case is:

```bash
pixi run snakemake --cores all results/EU150_w13_plow_smid_g_dr/networks/solved_2025.nc \
  --configfile config/test/config.dr-test.yaml \
               config/test/config.dr-eu100.yaml \
               config/test/config.dr-eu150-plow-smid.yaml \
               config/config.solver-thesis.yaml
```

For the other scenarios, replace the third file and use the `run: name:` from that file in the results path. All files are in `config/test/`.

| Scenario | Configuration file |
|---|---|
| Without demand response | `config.dr-eu150-nodr.yaml` |
| Participation (`plow`, `pmid`, `phigh`) and shift time (`slow`, `smid`, `shigh`) | `config.dr-eu150-<participation>-<shift time>.yaml` |
| Activation cost of 6.2, 12.4 and 49.6 EUR/MWh shifted | `config.dr-eu150-plow-smid-c*.yaml`, added after `config.dr-eu150-plow-smid.yaml` |
| One component per appliance instead of grouped | `config.dr-eu150-plow-smid-ungrouped.yaml`, added after `config.dr-eu150-plow-smid.yaml` |
| Weather years 2010 and 2020 | `config.dr-eu150-w10.yaml`, `config.dr-eu150-w20.yaml` |
| Weather years 2010 and 2020 without demand response | `config.dr-eu150-w10-nodr.yaml`, `config.dr-eu150-w20-nodr.yaml`, added after the file for the same weather year |

In the file names, `slow` means low shift times, `smid` the default shift times in the table above, and `shigh` high shift times. Use `config/config.solver-thesis-shigh.yaml` as the last file if the solver has numerical problems with high shift times.

### 4. Europe 2050 (150 nodes)

The 2050 runs need the demand file `data/demand_2050/eu150/electricity_demand_2050.nc`, which is not included in this repository. It is built with these scripts, in this order:

1. `thesis-tools/build_2050_country_demand.py`
2. `thesis-tools/build_2050_country_demand_tyndp.py`
3. `thesis-tools/build_2050_nodal_demand.py`

The input files and usage are described at the top of each script. `config/test/config.energy-totals.yaml` is used to build the `energy_totals.csv` they need.

The analysis then has three steps:

| Step | Description | Configuration file |
|---|---|---|
| 1 | Capacity expansion with zero CO2 emissions, without demand response | `config.dr-2050-expansion-eu150.yaml` |
| 2 | Operation with the capacities from step 1, without demand response | `config.dr-2050-ops-eu150-nodr.yaml` |
| 3 | Operation with the capacities from step 1, with demand response | `config.dr-2050-ops-eu150-dr.yaml` |

The full command for each step is given at the top of the configuration file. Step 1 must be finished before steps 2 and 3.

## Toy model

The toy models have one node, one appliance, 24 hours and given prices.

| File | Contents |
|---|---|
| `toy-model/new/model_A.py` | Model A: explicit pairing of reduced and recovered load |
| `toy-model/new/model_B.py` | Model B: running balance of shifted load, the formulation used in PyPSA-Eur |
| `toy-model/new/compare_a_b.py` | Compares the two models for a base case, edge cases and random cases |
| `toy-model/model_in_pypsa.py` | An early version of the load-shifting rules in a one-node PyPSA network |

They use packages that are already in the PyPSA-Eur environment. From the `pypsa-eur/` folder:

```bash
pixi run python ../toy-model/new/compare_a_b.py
```

## Data

The demand response data come from the openENTRANCE project and are downloaded by `prepare_dr_data.py`. They are not stored in this repository.

> O'Reilly, R., Cohen, J. and Reichl, J. (2022). *openENTRANCE - Case Study 1 - Residential Demand Response - Data and Scripts*. Zenodo. https://doi.org/10.5281/zenodo.7871106 (CC BY 4.0)

Other input data are retrieved by PyPSA-Eur, see [`pypsa-eur/doc/data_sources.md`](pypsa-eur/doc/data_sources.md). The 2050 demand scripts also use data from JRC POTEnCIA CETO 2025 and the ENTSO-E/ENTSOG TYNDP 2026, which must be downloaded separately.

## Citation

If you use this work, please cite it as described in [`CITATION.cff`](CITATION.cff). Please also cite [PyPSA-Eur](https://github.com/PyPSA/pypsa-eur) and the dataset above.

## Licence

Our own code is released under the [MIT licence](LICENSE). PyPSA-Eur is the work of the PyPSA-Eur authors, and the files in `pypsa-eur/` keep their original licences, see [`pypsa-eur/LICENSES/`](pypsa-eur/LICENSES) and [`pypsa-eur/REUSE.toml`](pypsa-eur/REUSE.toml).
