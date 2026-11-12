#!/usr/bin/env python
"""
Generate a gallery of European synthetic grids (one area per country).

For every entry of ``EXAMPLES`` this script:

1. builds transmission + MV + LV from OpenStreetMap with the country profile;
2. samples ``--samples`` Bayesian realisations (European traces);
3. runs a balanced power flow on realisation 0;
4. writes, under ``examples/<id>/``:
   ``base_network.json``, ``samples_*.csv``, ``opendss/master_sample_0.dss``,
   ``pandapower/net_sample_0.json``, ``map.png``, ``voltage.png``, ``summary.json``;
5. writes ``examples/README.md`` with a comparison table and the image gallery.

Needs internet access to the OSM Overpass/Nominatim APIs.

    python scripts/generate_country_examples.py                 # all examples
    python scripts/generate_country_examples.py --only fr_lyon de_berlin --samples 50
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback

#: id -> (profile, label, (lat, lon), distribution radius m, area type)
EXAMPLES = {
    "fr_lyon":        ("FR", "Lyon (Presqu'île), France",           (45.7600, 4.8340), 900,  "urban"),
    "fr_rural_auvergne": ("FR", "Saint-Flour area, France (rural)",  (45.0340, 3.0930), 1500, "rural"),
    "de_berlin":      ("DE", "Berlin (Kreuzberg), Germany",         (52.4990, 13.4030), 900, "urban"),
    "de_rural_bavaria": ("DE", "Bavarian village, Germany (rural)", (48.3900, 11.9600), 1500, "rural"),
    "it_milano":      ("IT", "Milano (Città Studi), Italy",         (45.4780, 9.2270), 900,  "urban"),
    "es_madrid":      ("ES", "Madrid (Chamberí), Spain",            (40.4350, -3.7040), 900, "urban"),
    "pt_porto":       ("PT", "Porto, Portugal",                     (41.1550, -8.6290), 900, "urban"),
    "nl_utrecht":     ("NL", "Utrecht, Netherlands",                (52.0900, 5.1210), 900,  "urban"),
    "be_gent":        ("BE", "Gent, Belgium",                       (51.0540, 3.7220), 900,  "urban"),
    "ch_zurich":      ("CH", "Zürich (Wiedikon), Switzerland",      (47.3700, 8.5200), 900,  "urban"),
    "at_graz":        ("AT", "Graz, Austria",                       (47.0700, 15.4390), 900, "urban"),
    "pl_krakow":      ("PL", "Kraków, Poland",                      (50.0610, 19.9370), 900, "urban"),
    "cz_brno":        ("CZ", "Brno, Czech Republic",                (49.1950, 16.6080), 900, "urban"),
    "se_uppsala":     ("SE", "Uppsala, Sweden",                     (59.8590, 17.6390), 900, "urban"),
    "dk_aarhus":      ("DK", "Aarhus, Denmark",                     (56.1570, 10.2110), 900, "urban"),
    "uk_manchester":  ("UK", "Manchester (Didsbury), United Kingdom", (53.4170, -2.2310), 900, "urban"),
    "gr_thessaloniki": ("GR", "Thessaloniki, Greece",               (40.6300, 22.9500), 900, "urban"),
}


#: Offline examples built from real OSM XML extracts shipped with the GraphHopper
#: test suite (Apache-2.0 repo; map data (c) OpenStreetMap contributors, ODbL).
#: id -> (profile, label, center or None (whole file), radius m, area, file name)
OFFLINE_EXAMPLES = {
    "de_bayreuth_osm": ("DE", "North Bayreuth, Germany (OSM extract 2013)", None, None, "rural", "north-bayreuth.osm.gz"),
    "at_krems_osm":    ("AT", "Krems an der Donau, Austria (OSM extract 2011)", None, None, "urban", "krems.osm.gz"),
    "ad_andorra_osm":  ("EU", "Andorra la Vella, Andorra (OSM extract 2013)", (42.5075, 1.5218), 2500, "urban",
                        "andorra.osm.gz"),
    "mc_monaco_osm":   ("FR", "Monaco (OSM extract)", None, None, "urban", "monaco.osm.gz"),
}
GRAPHHOPPER_REPO = "https://github.com/graphhopper/graphhopper"


def fetch_offline_extracts(dest):
    """Sparse-clone the OSM test extracts of the GraphHopper repository."""
    import subprocess
    files = os.path.join(dest, "graphhopper", "core", "files")
    if not os.path.isdir(files):
        os.makedirs(dest, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                        GRAPHHOPPER_REPO, os.path.join(dest, "graphhopper")], check=True)
        subprocess.run(["git", "-C", os.path.join(dest, "graphhopper"), "sparse-checkout", "set", "core/files"],
                       check=True)
    return files


def run_one(key, spec, out_root, n_samples, seed, transmission_radius, osm_file=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandapower as pp
    import bayesgrid as bg
    from bayesgrid.plotting_eu import network_summary, plot_european_network

    code, label, point, dist, area = spec[:5]
    out = os.path.join(out_root, key)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    net, _ = bg.create_european_network(point, query_type="point", dist=dist or 1000, profile=code,
                                        urban=(area == "urban"), include_transmission=True,
                                        transmission_radius=transmission_radius, osm_file=osm_file)
    samples = bg.generate_european_samples(net, n_samples=n_samples, profile=code,
                                           include_reliability=False,
                                           output_prefix=os.path.join(out, "samples"), random_seed=seed)
    pp.to_json(net, os.path.join(out, "base_network.json"))
    bg.save_european_network(net, samples, os.path.join(out, "pandapower"), fmt="pandapower",
                             profile=code, samples_to_write=[0])
    bg.save_european_network(net, samples, os.path.join(out, "opendss"), fmt="opendss",
                             profile=code, samples_to_write=[0])

    n0 = bg.apply_sample_to_pandapower(net, 0, samples, code, load_model="balanced")
    pp.runpp(n0)
    lv = n0.bus.voltage_level == "lv"
    summary = dict(id=key, country=code, label=label, area=area, point=point, dist_m=dist,
                   source=os.path.basename(osm_file) if osm_file else "OSM live",
                   **network_summary(net),
                   load_mw=float(n0.load.p_mw.sum()), converged=bool(n0.converged),
                   lv_vmin_pu=float(n0.res_bus.vm_pu[lv].min()),
                   max_mvlv_loading_pct=float(n0.res_trafo.loading_percent[n0.trafo.voltage_level == "mv/lv"].max()),
                   seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    select = getattr(pp, "select_subnet", None) or pp.toolbox.select_subnet
    dist_only = net.bus.voltage_level.isin(["mv", "lv"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    plot_european_network(net, ax=axes[0], title=f"{label} – whole system ({code})")
    plot_european_network(select(net, net.bus.index[dist_only]), ax=axes[1],
                          title="Distribution: MV feeders, MV/LV substations, LV networks", legend=False)
    fig.savefig(os.path.join(out, "map.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 7))
    sub = select(n0, n0.bus.index[dist_only])
    plot_european_network(sub, ax=ax, title=f"{label} – |V| sample 0", show_trafos=False,
                          voltage=n0.res_bus.vm_pu.loc[sub.bus.index].values, legend=False)
    fig.savefig(os.path.join(out, "voltage.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    return summary


def write_index(out_root, summaries):
    rows = ["| Example | Profile | MV kV | Transmission kV | Primaries | MV/LV subst. (median kVA) | MV km | LV km | "
            "Customers | Load MW | LV Vmin |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        rows.append(f"| [{s['label']}]({s['id']}/) | {s['country']} | {', '.join(f'{v:g}' for v in s['mv_kv'])} | "
                    f"{', '.join(f'{v:g}' for v in s['transmission_kv']) or '–'} | {s['primaries']} | "
                    f"{s['mv_lv_substations']} ({s['median_mv_lv_kva']:.0f}) | {s['mv_km']:.1f} | {s['lv_km']:.1f} | "
                    f"{s['customers']} | {s['load_mw']:.2f} | {s['lv_vmin_pu']:.3f} |")
    gallery = []
    for s in summaries:
        gallery.append(f"### {s['label']}\n\n<p><img src=\"{s['id']}/map.png\" width=\"48%\"/> "
                       f"<img src=\"{s['id']}/voltage.png\" width=\"48%\"/></p>\n")
    txt = ("# European example grids\n\nGenerated with `scripts/generate_country_examples.py` "
           "(OpenStreetMap topology, country profiles, European traces; sample 0 power flow). "
           "`--offline` examples use dated OSM XML extracts from the GraphHopper test suite "
           "(map data © OpenStreetMap contributors, ODbL).\n\n"
           + "\n".join(rows) + "\n\n" + "\n".join(gallery))
    with open(os.path.join(out_root, "README.md"), "w") as f:
        f.write(txt)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="examples")
    ap.add_argument("--only", nargs="*", choices=sorted(EXAMPLES) + sorted(OFFLINE_EXAMPLES))
    ap.add_argument("--offline", action="store_true",
                    help="build the OFFLINE_EXAMPLES from local OSM extracts (no Overpass access needed)")
    ap.add_argument("--extracts-dir", default=os.path.join(os.path.expanduser("~"), ".cache", "bayesgrid", "osm"))
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transmission-radius", type=float, default=8000.0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    summaries = []
    catalogue = {**EXAMPLES, **OFFLINE_EXAMPLES}
    keys = a.only or (list(OFFLINE_EXAMPLES) if a.offline else list(EXAMPLES))
    files_dir = fetch_offline_extracts(a.extracts_dir) if any(k in OFFLINE_EXAMPLES for k in keys) else None
    for key in keys:
        print(f"\n===== {key} =====")
        spec = catalogue[key]
        osm_file = os.path.join(files_dir, spec[5]) if key in OFFLINE_EXAMPLES else None
        try:
            summaries.append(run_one(key, spec, a.out, a.samples, a.seed, a.transmission_radius, osm_file))
        except Exception:
            traceback.print_exc()
    # keep previously generated examples in the index
    for key in catalogue:
        p = os.path.join(a.out, key, "summary.json")
        if os.path.exists(p) and key not in {s["id"] for s in summaries}:
            with open(p) as f:
                summaries.append(json.load(f))
    order = list(OFFLINE_EXAMPLES) + list(EXAMPLES)
    summaries.sort(key=lambda s: order.index(s["id"]))
    write_index(a.out, summaries)
    print(f"\nWrote {len(summaries)} examples to {a.out}/README.md")


if __name__ == "__main__":
    main()
