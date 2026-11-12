# bayesgrid for Europe

This branch adds a **European extension** to `bayesgrid`. It generates synthetic, probabilistic
transmission and distribution grids (HV/EHV → MV → LV) that follow European conventions.
It can train on open European data: SimBench, plus Enedis, Agence ORE and RTE/ODRE for France.

<<<<<<< HEAD
> **Looking for European grids?** This fork's front page is [.github/README.md](.github/README.md) (European
> extension). This file is the original bayesgrid README.


[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)

**`bayesgrid`** is an open-source Python toolbox for generating synthetic, probabilistic power transmission and distribution systems for any geographical location worldwide. 

By integrating real-world street data from **OpenStreetMap (OSM)** with **Bayesian Hierarchical Models (BHM)**, `bayesgrid` overcomes the scarcity of public utility data. Unlike deterministic tools that output a single static grid, `bayesgrid` generates statistically rigorous *ensembles* of physically feasible networks, allowing researchers to accurately quantify uncertainty in modern power system studies.
=======
The original API is unchanged. Every new behaviour is opt-in through a `profile` argument.
`profile=None` (the default) uses exactly the original Brazilian/American conventions.
>>>>>>> ff902497a128108b465edbc1719121327125c25c

---

## 1. Why the original code does not fit European grids

| Aspect | Original (`profile=None`, "BR") | Europe (`profile="FR"`, `"DE"`, …) |
|---|---|---|
| Frequency | 60 Hz (OpenDSS default, Carson constants per mile) | **50 Hz** (`DefaultBaseFrequency=50`, `net.f_hz=50`) |
| LV | 127/220 V, stored as 0.127 kV line-to-neutral | **400/230 V three-phase four-wire**, stored as 0.4 kV line-to-line |
| MV | 13.8 kV everywhere | Country MV level: FR 20 kV, DE 10/20 kV, IT 15/20 kV, UK 11 kV … (or the level from the OSM `voltage` tag of the primary substation) |
| MV laterals | Single- and two-phase laterals, single-phase MV/LV transformers | **Always three-phase**; MV/LV transformers are three-phase Dyn |
| MV/LV split | Degree-1 street chains become LV; one 630 kVA transformer at each junction | **Secondary substations placed by LV feeder radius**: urban ≈ 250 m, rural ≈ 500–600 m. Transformer sized 50…1000 kVA from the number of customers |
| Phase model | Graph-consistent scan model (descendant phases ⊂ ancestor phases) | Every network bus is ABC. Customers connect 1-ph (A/B/C) or 3-ph at the service point. Fast vectorised sampler, no scan model |
| HV/EHV classes | 69/115/138/161/230/345/500 kV | ENTSO-E classes per country, e.g. FR 63/90/225/400 kV, DE 110/220/380 kV, UK 33/66/132/275/400 kV |
| Transmission model | Bus voltage = max incident voltage; generators as extra slacks | One bus per (station, voltage). OSM `circuits` merged. Station transformers couple levels. HV/MV transformer at each primary. One system slack |
| Line types | `NAYY 4x50 SE` / `NAYY 4x150 SE` for everything | Urban cable vs rural overhead types per country, e.g. FR `HTA_Al_3x240_souterrain`, `BT_Torsade_3x70+54.6_aerien` |
| Training data | Brazilian utility | SimBench (DE) for power/phase and MV/LV impedance; Enedis/ORE/RTE for French topology and reliability calibration |

All conventions live in `bayesgrid/regions.py` as a `GridProfile`. Available profiles:
`EU FR DE IT ES PT NL BE LU CH AT PL CZ SK HU RO BG GR HR SI DK SE NO FI EE LV LT IE UK` and the legacy `BR`.

To customise one, override fields:

```python
import bayesgrid as bg
my_fr = bg.get_profile("FR").with_overrides(code="FR_RURAL", lv_radius_rural_m=800, mv_kv=15.0)
bg.register_profile(my_fr)
```

---

## 2. Quick start

```python
import bayesgrid as bg

# Transmission + MV + LV around Lyon, French conventions
net, info = bg.create_european_network((45.7640, 4.8357), query_type="point",
                                       dist=1500, profile="FR")

# Bayesian parameters (European traces), reliability calibrated to regional targets
samples = bg.generate_european_samples(net, n_samples=100, profile="FR",
                                       reliability_targets=dict(saifi=0.8, saidi=60),
                                       output_prefix="lyon")

# Export: pandapower JSON (asymmetric loads, 50 Hz) and/or OpenDSS
bg.save_european_network(net, samples, "lyon_pp", fmt="pandapower", profile="FR")
bg.save_european_network(net, samples, "lyon_dss", fmt="opendss", profile="FR")
```

The original entry points also accept the profile:

```python
net, G_forest, sub_map, feeders = bg.create_multi_feeder_network((48.85, 2.35), "point", 1500, profile="FR")
net, G_trans = bg.build_transmission_generation_network(net, dist_radius=15000, profile="FR")
bg.generate_and_save_full_system_data(net, n_samples=100, output_prefix="paris", profile="FR")
bg.save_synthetic_network(net, "paris_bus_power_and_phase_SAMPLES.csv", None, None,
                          "paris_line_impedance_SAMPLES.csv", "out", format="opendss", profile="FR")
```

Command line: `python scripts/europe_quickstart.py --point 48.8414 2.2530 --dist 1200 --profile FR --out out_paris`.

### Real French topology (Enedis / ORE / RTE)

```python
from bayesgrid.data.enedis import fetch_enedis_layers, build_enedis_network, enedis_structure_stats
from bayesgrid.data.rte import fetch_rte_layers, rte_transmission_graph
from bayesgrid.european import build_european_transmission

bbox = dict(north=48.85, south=48.83, east=2.27, west=2.24)
layers = fetch_enedis_layers(bbox)              # HTA/BT lines, postes HTA/BT, postes source
net = build_enedis_network(layers, profile="FR")  # real topology, synthetic parameters
print(enedis_structure_stats(layers))           # LV radius, underground share ... -> tune the profile

G_rte = rte_transmission_graph(fetch_rte_layers(dict(north=48.95, south=48.75, east=2.45, west=2.05)))
net, _ = build_european_transmission(net, profile="FR", G_trans=G_rte, include_generators=False)
```

Pass `portal="ore"` to `fetch_enedis_layers` to cover every French DSO through Agence ORE, including the
local DSOs ("ELD"). Dataset ids are resolved at run time, with a fallback catalog search, so renamed
datasets still work.

---

## 3. Data and training

| Model | Training data | Notes |
|---|---|---|
| Power & phase (per service connection) | SimBench `1-MVLV-{rural,semiurb,urban,comm}-all-0-sw` LV loads (~29 k customer buses) | SimBench has no phase data. Phases are labelled by rule: connections ≤ `single_phase_max_kva` (DE: 4.6 kVA, VDE-AR-N 4100) go single-phase on a random phase, larger ones are balanced three-phase |
| MV impedance R1/X1 | SimBench MV lines (476 segments, NA2XS2Y cables and Al/St overhead) | Gamma mixture by electrical-distance zone |
| LV impedance R1/X1 | SimBench LV cables (~30 k segments, NAYY 4x150/4x240) | 1 % jitter, because the cable catalogue is discrete |
| Reliability (CAIFI/CAIDI) | Legacy traces + **calibration** | No open European source publishes per-bus interruption data. The spatial structure is kept and rescaled to regional SAIFI/SAIDI, e.g. Enedis critère B per département or CEER benchmarking values |
| Topology calibration | SimBench LV grids (median urban: 630 kVA, ~104 connections, ~260 m radius, ~58 connections/km), Enedis layers | `simbench_structure_stats()` and `enedis_structure_stats()` |

Train or retrain the traces:

```bash
pip install -e ".[europe]"                         # simbench, requests
python scripts/train_european_traces.py --quick    # ~30 min on 2 cores
python scripts/train_european_traces.py --n-buses 8000 --n-lv-lines 8000 \
       --draws 1000 --tune 1000 --chains 4 --cores 4   # production
# your own data (e.g. a DSO export or Enedis-derived tables)
python scripts/train_european_traces.py --bus-table my_bus.csv --line-table my_lines.csv
```

Traces are written to `src/bayesgrid/traces/eu/` and loaded automatically when you pass `region=` /
`profile=`. To load them from another folder, set `BAYESGRID_TRACE_DIR`. The traces shipped on this
branch come from the `--quick` run (1,500 customer buses, 2,000 LV lines, 300+300 draws × 2 chains).
They are good for development, but retrain them with the production settings before you publish results.

If HDF5 (h5py/h5netcdf) is not available, traces are stored as a portable folder of NetCDF-3 files.
`bayesgrid.trace_io.convert_trace(folder)` turns that folder into a single `.nc` file.

### Validation of the shipped quick traces

Posterior predictive checks against the SimBench training data:

| | Data p5 / p50 / p95 | Generated p5 / p50 / p95 |
|---|---|---|
| MV R1 (Ω/km) | 0.078 / 0.253 / 0.594 | 0.087 / 0.269 / 0.614 |
| MV X1 (Ω/km) | 0.094 / 0.119 / 0.372 | 0.097 / 0.122 / 0.384 |
| LV R1 (Ω/km) | 0.127 / 0.207 / 0.207 | 0.125 / 0.204 / 0.209 |
| Connection power (kW) | 1.0 / 3.0 / 11.0 | 2.4 / 4.6 / 9.7 |
| Phase share A/B/C/ABC/2-ph | 25 / 25 / 24 / 21 / 5 % | 25 / 25 / 24 / 19 / 7 % |

Sampler diagnostics:

* Power/phase model: max R̂ = 1.02, no divergences.
* MV R1 model: max R̂ = 1.01.
* MV X1, LV R1 and LV X1 models: high R̂. The LV catalogue has only two cable types, and LV X1 is
  almost constant, so a 3-component Gamma mixture is not identifiable there. The predictive
  distributions above are still accurate. For publication-grade traces, use more draws and chains.
* The power model's single global "potential power" per category (inherited from the original model)
  reproduces the median but under-disperses the tails.

---

## 4. Modelling choices and limitations

* **Customers per bus.** An OSM or Enedis node stands for a street segment, not one house.
  `bus.n_customers` is the incident LV length × the profile density. Sampled connection power is
  multiplied by `n·g(n)`, where `g` is a Velander-type coincidence factor with g(∞) = 0.2. The phase
  unbalance shrinks like 1/√n.
* **LV networks** are radial shortest-path trees inside the street mesh. Each one is centred on its
  secondary substation and stays within the profile radius. MV and LV are separate radial layers on
  the same streets. Normally-open points and meshed LV operation (common in some cities) are not modelled.
* **Line types:** urban means underground cable, rural means overhead. The split comes from the median
  street length and can be forced with `urban=True/False`. Measured Enedis underground shares can be
  used to refine it.
* **Transmission** quality depends on OSM tagging around the area. Untagged lines get the profile's
  `default_transmission_kv`, and 16.7 Hz railway lines are dropped. For France, prefer the official
  RTE layers (`--rte`).
* **Generators:** OSM `power=plant` objects become `gen` (thermal/hydro/nuclear) or `sgen` (wind/solar)
  elements. They use the rated output from the plant tag, or 10 MW when it is missing.
* The electrical tables in `regions.py` are typical engineering values from data sheets, pandapower
  and SimBench types. They are not the data of specific assets.

---

## 5. Example grids: a whole system from an OpenStreetMap region

This works like the original bayesgrid: you give a region, and you get transmission, MV and LV in one
pandapower net.

```python
net, info = bg.create_european_network("Bayreuth, Germany", query_type="city", profile="DE")   # live OSM
net, info = bg.create_european_network((49.99, 11.58), "point", dist=3000, profile="DE")       # point + radius
net, info = bg.create_european_network(None, osm_file="north-bayreuth.osm.gz", profile="DE")  # local extract
bg.plot_european_network(net)
```

Live OSM needs internet access to Overpass/Nominatim. `osm_file=` reads any OSM XML extract
(`.osm`, `.osm.gz` or `.osm.bz2`), for example one cut from a Geofabrik file with
`osmium extract -b W,S,E,N country.osm.pbf -o area.osm`. It needs neither osmnx nor internet access.

How the region is turned into a grid:

* **Primary substations** come from OSM `power=substation`. Untagged substations become HV/MV
  primaries only if an HV line ends within 300 m; otherwise they are MV/LV kiosks. OSM objects within
  500 m of each other are merged into one station. If none are found, the tool places one synthetic
  primary per 60 km of streets, using k-means on the street graph.
* **MV and LV networks** follow the real street geometry.
* **HV/EHV lines** keep every tower, so a primary is looped into the nearest point of a line.
* **Grid equivalents:** each separate part of the transmission grid gets its own external-grid
  equivalent (slack), because lines in a cut-out often only meet outside the area.

`scripts/generate_country_examples.py --offline` builds the gallery in [`examples/`](examples/). It uses
real, dated OSM extracts from the GraphHopper test suite (map data © OpenStreetMap contributors, ODbL):
North Bayreuth (DE), Krems (AT), Andorra and Monaco. Without `--offline`, it builds 17 areas in
15 countries from live OSM.

<p><img src="examples/de_bayreuth_osm/map.png" width="49%"/> <img src="examples/at_krems_osm/map.png" width="49%"/></p>

---

## 6. Tests

```bash
pytest test/test_european.py      # runs offline: synthetic street meshes, mocked open-data APIs
```
