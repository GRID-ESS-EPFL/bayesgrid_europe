# European example grids

Generated with `scripts/generate_country_examples.py` (OpenStreetMap topology, country profiles, European traces; sample 0 power flow). `--offline` examples use dated OSM XML extracts from the GraphHopper test suite (map data © OpenStreetMap contributors, ODbL).

| Example | Profile | MV kV | Transmission kV | Primaries | MV/LV subst. (median kVA) | MV km | LV km | Customers | Load MW | LV Vmin |
|---|---|---|---|---|---|---|---|---|---|---|
| [North Bayreuth, Germany (OSM extract 2013)](de_bayreuth_osm/) | DE | 20 | 110 | 2 | 123 (100) | 115.3 | 83.3 | 3085 | 5.43 | 0.936 |
| [Krems an der Donau, Austria (OSM extract 2011)](at_krems_osm/) | AT | 20 | 110 | 6 | 98 (100) | 54.3 | 23.2 | 1455 | 2.79 | 0.964 |
| [Andorra la Vella, Andorra (OSM extract 2013)](ad_andorra_osm/) | EU | 20 | 150 | 1 | 71 (100) | 39.6 | 21.9 | 1373 | 2.62 | 0.962 |
| [Monaco (OSM extract)](mc_monaco_osm/) | FR | 20 | – | 1 | 64 (100) | 28.7 | 22.8 | 1451 | 2.69 | 0.965 |

### North Bayreuth, Germany (OSM extract 2013)

<p><img src="de_bayreuth_osm/map.png" width="48%"/> <img src="de_bayreuth_osm/voltage.png" width="48%"/></p>

### Krems an der Donau, Austria (OSM extract 2011)

<p><img src="at_krems_osm/map.png" width="48%"/> <img src="at_krems_osm/voltage.png" width="48%"/></p>

### Andorra la Vella, Andorra (OSM extract 2013)

<p><img src="ad_andorra_osm/map.png" width="48%"/> <img src="ad_andorra_osm/voltage.png" width="48%"/></p>

### Monaco (OSM extract)

<p><img src="mc_monaco_osm/map.png" width="48%"/> <img src="mc_monaco_osm/voltage.png" width="48%"/></p>
