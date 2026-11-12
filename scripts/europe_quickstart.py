#!/usr/bin/env python
"""
End-to-end European synthetic grid (transmission + MV + LV) for any place.

Examples
--------
OSM streets + OSM transmission, generic profile of the country::

    python scripts/europe_quickstart.py --point 45.7640 4.8357 --dist 1500 --profile FR --out out_lyon

Real French topology from Enedis open data + RTE transmission lines::

    python scripts/europe_quickstart.py --point 48.8414 2.2530 --dist 1200 --profile FR \\
        --source enedis --rte --enedis-reliability --out out_paris16

Any other country (profile codes: ``python -c "import bayesgrid; print(bayesgrid.list_profiles())"``)::

    python scripts/europe_quickstart.py --point 52.5200 13.4050 --dist 1500 --profile DE --out out_berlin
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np


def _bbox(lat, lon, dist_m):
    dlat = dist_m / 111_000.0
    dlon = dist_m / (111_000.0 * math.cos(math.radians(lat)))
    return dict(north=lat + dlat, south=lat - dlat, east=lon + dlon, west=lon - dlon)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--point", nargs=2, type=float, required=True, metavar=("LAT", "LON"))
    ap.add_argument("--dist", type=float, default=1500.0, help="radius of the distribution area (m)")
    ap.add_argument("--profile", default="EU")
    ap.add_argument("--source", choices=["osm", "enedis", "ore"], default="osm",
                    help="distribution topology: OSM streets, or real Enedis / ORE network (France)")
    ap.add_argument("--rte", action="store_true", help="use RTE (ODRE) transmission lines instead of OSM")
    ap.add_argument("--no-transmission", action="store_true")
    ap.add_argument("--transmission-radius", type=float, default=None)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--saifi", type=float, help="target interruptions/customer/year")
    ap.add_argument("--saidi", type=float, help="target minutes/customer/year")
    ap.add_argument("--enedis-reliability", action="store_true",
                    help="(France) take SAIDI/SAIFI targets from Enedis open data for --departement")
    ap.add_argument("--departement", default=None)
    ap.add_argument("--formats", nargs="*", default=["pandapower", "opendss"])
    ap.add_argument("--out", default="out_europe")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import pandapower as pp
    import bayesgrid as bg
    from bayesgrid.european import build_european_transmission

    prof = bg.get_profile(a.profile)
    os.makedirs(a.out, exist_ok=True)
    lat, lon = a.point

    # 1. distribution ------------------------------------------------------------
    if a.source == "osm":
        net, info = bg.create_european_network((lat, lon), query_type="point", dist=a.dist, profile=prof,
                                               include_transmission=False)
    else:
        from bayesgrid.data.enedis import build_enedis_network, enedis_structure_stats, fetch_enedis_layers
        layers = fetch_enedis_layers(_bbox(lat, lon, a.dist), portal=a.source)
        stats = enedis_structure_stats(layers)
        print({k: v for k, v in stats.items() if k != "per_poste"})
        net = build_enedis_network(layers, profile=prof)

    # 2. transmission --------------------------------------------------------------
    if not a.no_transmission:
        G_t = None
        radius = a.transmission_radius or max(5 * a.dist, 10000)
        if a.rte:
            from bayesgrid.data.rte import fetch_rte_layers, rte_transmission_graph
            G_t = rte_transmission_graph(fetch_rte_layers(_bbox(lat, lon, radius)))
        net, _ = build_european_transmission(net, profile=prof, dist_radius=radius, query_point=(lat, lon),
                                             G_trans=G_t)

    # 3. Bayesian parameters ------------------------------------------------------
    targets = {}
    if a.saifi:
        targets["saifi"] = a.saifi
    if a.saidi:
        targets["saidi"] = a.saidi
    if a.enedis_reliability:
        from bayesgrid.data.enedis import fetch_enedis_reliability, reliability_targets_from_table
        dur = fetch_enedis_reliability("duration")
        frq = fetch_enedis_reliability("frequency")
        filt = {"code_departement": a.departement} if a.departement else None
        targets.update(reliability_targets_from_table(dur, frq, filters=filt))
        print("Reliability targets from Enedis:", targets)
    prefix = os.path.join(a.out, "system")
    samples = bg.generate_european_samples(net, n_samples=a.samples, profile=prof,
                                           reliability_targets=targets or None, output_prefix=prefix,
                                           random_seed=a.seed)
    pp.to_json(net, os.path.join(a.out, "base_network.json"))

    # 4. export + quick power-flow check -------------------------------------------
    for fmt in a.formats:
        files = bg.save_european_network(net, samples, os.path.join(a.out, fmt), fmt=fmt, profile=prof)
        print(f"{fmt}: {len(files)} files")
    n0 = bg.apply_sample_to_pandapower(net, 0, samples, prof, load_model="balanced")
    pp.runpp(n0)
    lv = n0.bus.voltage_level == "lv"
    print(f"Sample 0: {len(net.bus)} buses ({lv.sum()} LV), {len(net.trafo)} trafos, "
          f"load {n0.load.p_mw.sum():.2f} MW, Vmin LV {n0.res_bus.vm_pu[lv].min():.3f} pu, "
          f"max trafo loading {n0.res_trafo.loading_percent.max():.0f} %")


if __name__ == "__main__":
    main()
