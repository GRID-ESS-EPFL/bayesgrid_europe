
# bayesgrid

> **Looking for European grids?** This fork's front page is [.github/README.md](.github/README.md) (European
> extension). This file is the original bayesgrid README.


[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)

**`bayesgrid`** is an open-source Python toolbox for generating synthetic, probabilistic power transmission and distribution systems for any geographical location worldwide. 

By integrating real-world street data from **OpenStreetMap (OSM)** with **Bayesian Hierarchical Models (BHM)**, `bayesgrid` overcomes the scarcity of public utility data. Unlike deterministic tools that output a single static grid, `bayesgrid` generates statistically rigorous *ensembles* of physically feasible networks, allowing researchers to accurately quantify uncertainty in modern power system studies.

---

## Key Features

* **Global Applicability**: Generate geographically accurate synthetic grids for any city, neighborhood, or bounding box worldwide using OpenStreetMap.
* **Probabilistic & Stochastic**: Treats grid parameters as random variables, generating multiple distinct network realizations for robust Monte Carlo simulations and uncertainty quantification.
* **3-Phase Unbalanced Modeling**: Ensures strict topological phase-consistency (downstream phases are subsets of upstream phases) while modeling detailed unbalanced active and reactive power demands.
* **Built-in Reliability Indices**: Uniquely incorporates critical customer-centric reliability metrics—**CAIFI** (interruption frequency) and **CAIDI** (interruption duration)—directly into the synthetic grid.
* **Ready-to-Simulate Exports**: Seamlessly export generated grid ensembles into standard formats compatible with **OpenDSS** and **Pandapower**.
* **European Grids (new)**: Country profiles for 28 European countries, with 50 Hz, 400/230 V four-wire LV, three-phase MV and ENTSO-E transmission voltage classes. Traces are trained on open European data (SimBench), and there are loaders for French open data (Enedis, ORE, RTE). See [European grids](#european-grids).
* **Custom Data Training**: Use the pre-trained models (based on a massive Brazilian utility dataset) right out of the box, or train the Bayesian models on your own custom datasets.

---

## How It Works

The framework consists of data standardization, topology estimation via OSM, Bayesian learning, and transfer learning to project probabilistic parameters onto the generated geographic topology.

![bayesgrid overview](docs/images/bayes_grid_explaining_the_tool_v3.svg)

### The Core Modules
The tool abstracts complex Bayesian statistics into an accessible API with 5 main modules:
1. **Core Bayesian Models**: `BayesianPowerModel`, `BayesianImpedanceModel`, `BayesianFrequencyModel`, and `BayesianDurationModel`.
2. **Learning**: Train the models with user-defined datasets using the NUTS sampler.
3. **Topology Generation**: Fetch street graphs via queries like City Name, Bounding Box, or Coordinates.
4. **Transfer Learning**: Sample physically consistent electrical and reliability parameters conditioned on the new topology.
5. **Export**: Save to `.dss` (OpenDSS) or `.json` (Pandapower).

![bayesgrid modules](docs/images/bayes_grid_main_modules_v3.svg)

---

## Installation

We recommend installing `bayesgrid` inside a virtual environment to manage dependencies cleanly. Below is an example setup using `conda`:


### 1. Create and activate a new virtual environment
```bash
conda create -n bayes_grid_venv python=3.11
```
```bash
conda activate bayes_grid_venv
```

### 2. Clone the repository
```bash
git clone https://github.com/HenriqueCaetano1/bayesgrid
```

### 3. Navigate into the project directory
```bash
cd bayesgrid
```

### 4. Install the package in editable/development mode
```bash
pip install -e .
```

### Note: If you get errors related to the cairo library, this may be due to your path variables. Here is a workaround (do this while within the bayesgrid folder):
### Delete your current venv
```bash
conda deactivate
```
```bash
conda env remove -n bayes_grid_venv
```

### Recreate the venv
```bash
conda create -n bayes_grid_venv python=3.11
```
```bash
conda activate bayes_grid_venv
```

### Install cairo
```bash
conda install -c conda-forge cairo cairocffi pycairo
```

### Reinstall bayesgrid
```bash
pip install -e .
```
## Quick Start

Creating a full synthetic grid ensemble from scratch requires just a few lines of code. The following example generates 1,000 distinct realizations for a 1.5 km radius around São Paulo, Brazil.

```python
import bayesgrid as bg

# Step 1: Initialize Bayesian Models 
# (Automatically loads pre-trained parameters)
bpm = bg.BayesianPowerModel()
bim = bg.BayesianImpedanceModel()
bfm = bg.BayesianFrequencyModel()
bdm = bg.BayesianDurationModel()

# Step 2: Generate Topology from OpenStreetMap 
graph, hop_zone_list, source_bus = bg.create_osm_pandapower_network(
    query_type="address",
    query="Sao Paulo, Brazil",
    dist=1500
)

# Step 3: Synthesis via Transfer Learning 
# (Generates 1000 probabilistic samples for the target region)
bpm.generate_consistent_data(graph, hop_zone_list, source_bus, n=1000)
bim.generate_consistent_data(graph, hop_zone_list, source_bus, n=1000)
bfm.generate_consistent_data(graph, hop_zone_list, source_bus, n=1000)
bdm.generate_consistent_data(graph, hop_zone_list, source_bus, n=1000)

# Step 4: Export to Simulation Formats 
# (Saves files ready for unbalanced power flow analysis)
bg.save_synthetic_network(
    base_net=graph, 
    format="opendss", 
    output_dir="./synthetic_grids"
)
```

---
### Comprehensive Multi-Feeder & Transmission Modeling

The script above generates a complete, interconnected power system. By providing a geographic center point (e.g., coordinates `-23.649, -46.702`) and a radius, `bayesgrid` leverages pre-trained priors to automatically estimate a full-scale grid topology. The tool accounts for **multiple feeders** and can integrated with the **transmission level** grid:

<p align="center">
  <img src="docs/images/sao_paulo_voronoi.png" width="32%" />
  <img src="docs/images/sao_paulo_voltage_level.png" width="32%" />
  <img src="docs/images/sao_paulo_complete.png" width="32%" />
</p>

* **Multi-Feeder Topology (Left):** Black dots denote primary substations. The framework uses a Voronoi-based algorithm to partition the region into distinct service areas (represented by different colors), accurately modeling the multi-feeder nature of real urban grids.
* **Distribution Level (Center):** Automated spatial placement of distribution-level transformers and allocation of voltage levels across the network.
* **Transmission Integration (Right):** The generated distribution system is seamlessly integrated with the upstream high-voltage transmission network, enabling comprehensive macro-level stability and planning studies.

*(Note: While the tool generates the entire interconnected topology, downstream visualizations and probabilistic analyses can be easily filtered to focus on a single feeder for high-resolution studies.)*

## European grids

Give `bayesgrid` a region, and it returns the **whole European power system** as one pandapower network:

* HV/EHV transmission lines and substations from OpenStreetMap;
* HV/MV primary substations;
* three-phase MV feeders;
* MV/LV secondary substations, sized from the customers they supply;
* 400/230 V four-wire LV networks along the real streets.

Bayesian ensembles for power and phase, line impedance and reliability are then sampled on top of the network.

```python
import bayesgrid as bg

net, info = bg.create_european_network("Bayreuth, Germany", query_type="city", profile="DE")   # live OSM
# or offline, from any OSM XML extract (.osm / .osm.gz / .osm.bz2):
net, info = bg.create_european_network(None, osm_file="north-bayreuth.osm.gz", profile="DE")

samples = bg.generate_european_samples(net, n_samples=100, profile="DE", output_prefix="bayreuth")
bg.save_european_network(net, samples, "bayreuth_dss", fmt="opendss", profile="DE")
bg.plot_european_network(net)
```

<p align="center">
  <img src="examples/de_bayreuth_osm/map.png" width="98%" />
</p>
<p align="center">
  <img src="examples/at_krems_osm/map.png" width="49%" />
  <img src="examples/ad_andorra_osm/map.png" width="49%" />
</p>
<p align="center">
  <img src="examples/de_bayreuth_osm/voltage.png" width="32%" />
  <img src="examples/at_krems_osm/voltage.png" width="32%" />
  <img src="examples/mc_monaco_osm/voltage.png" width="32%" />
</p>

| Example (OSM extract) | Profile | Transmission | Primaries | MV/LV subst. | MV km | LV km | Customers | Peak load | LV V<sub>min</sub> |
|---|---|---|---|---|---|---|---|---|---|
| [North Bayreuth, DE](examples/de_bayreuth_osm/) | DE | 110 kV | 2 | 123 | 115 | 83 | 3085 | 5.4 MW | 0.936 pu |
| [Krems an der Donau, AT](examples/at_krems_osm/) | AT | 110 kV | 6 | 98 | 54 | 23 | 1455 | 2.8 MW | 0.964 pu |
| [Andorra la Vella, AD](examples/ad_andorra_osm/) | EU | 150 kV | 1 | 71 | 40 | 22 | 1373 | 2.6 MW | 0.962 pu |
| [Monaco, MC](examples/mc_monaco_osm/) | FR | – | 1 | 64 | 29 | 23 | 1451 | 2.7 MW | 0.965 pu |

*Top: the whole system (left panel) and its MV/LV distribution grid (right panel). Bottom: |V| of one
Bayesian realisation at coincident peak. Map data © OpenStreetMap contributors (ODbL), from dated
extracts (2011–2013) in the GraphHopper test suite. To regenerate them, or to build 17 areas in 15
countries from live OSM, run `python scripts/generate_country_examples.py [--offline]`.*

What changes compared with the original (Brazil/Americas) conventions:

| | Original (`profile=None`) | Europe (`profile="FR"`, `"DE"`, `"IT"`, `"UK"` …) |
|---|---|---|
| Frequency | 60 Hz | 50 Hz |
| LV | 127/220 V | 400/230 V three-phase four-wire |
| MV | 13.8 kV, single-phase laterals | Country level (FR 20 kV, DE 10/20 kV, UK 11 kV …), always three-phase |
| MV/LV transformers | 630 kVA at every lateral junction | Placed by LV feeder radius, 50–1000 kVA sized from coincident customer peak |
| Transmission | 69–500 kV (North America) | ENTSO-E classes per country (FR 63/90/225/400, DE 110/220/380 kV …) |
| Training data | Brazilian utility | SimBench (open European grids). France: Enedis/ORE topology, RTE lines, Enedis quality-of-supply data |

Full documentation:

* [README_EUROPE.md](README_EUROPE.md)
* the LaTeX/PDF manual [`docs/latex/bayesgrid_europe.pdf`](docs/latex/bayesgrid_europe.pdf)
* the tutorial `notebook_tutorials/7 European grids - transmission, MV and LV.ipynb`

## Documentation & Tutorials

A step-by-step tutorial on how to use the package can be found in the `notebook_tutorials` directory.

These notebooks cover:

* Basic topology generation.
* How to use pre-trained models vs. training on your own data.
* Exporting and running power flow simulations in OpenDSS/Pandapower.
* Visualizing uncertainty and reliability distributions.

---

## Gallery: Generated Ensembles

Because `bayesgrid` is probabilistic, generating multiple instances yields different, yet physically viable, phase allocations and power demands for the exact same geographic topology. Below are three distinct phase-allocation samples generated for the exact same underlying street topology. The framework guarantees that downstream branches always respect the phase constraints of their parent nodes.


<p align="center">
<img src="docs/images/3_samples_together.png" />
</p>


`bayesgrid` scales globally. You can generate detailed topologies for virtually any location on earth. Below are topologies generated for São Paulo, Los Angeles, Madrid, New York, and Tokyo.


<p align="center">
<img src="docs/images/sao_paulo_voronoi.png" width="19%" />
<img src="docs/images/los_angeles_voronoi.png" width="19%" />
<img src="docs/images/madrid_voronoi.png" width="19%" />
<img src="docs/images/new_york_voronoi.png" width="19%" />
<img src="docs/images/tokyo_voronoi.png" width="19%" />
</p>


---

## Citation

Caetano, Henrique O., Rahul K. Gupta, and Carlos D. Maciel. "bayesgrid: An Open-Source Python Tool for Generating Probabilistic Synthetic Transmission-Distribution Grids Using Bayesian Hierarchical Models." arXiv preprint arXiv:2603.04393 (2026).

---

## License

The code in this repository is licensed under the **MIT License** (MIT).
See `LICENSE.txt <LICENSE.txt>`_ for rights and obligations.


