"""Offline tests for the European extension."""
import json
import math
import os

import networkx as nx
import numpy as np
import pandas as pd
import pandapower as pp
import pytest

from conftest import requires_eu_traces, requires_pymc, requires_simbench

import bayesgrid as bg
from bayesgrid import regions
from bayesgrid.european import (_aggregate_customers, build_transmission_layer, calibrate_reliability_samples,
                                compute_european_zones, connect_distribution_to_transmission,
                                parse_voltages_kv, place_secondary_substations)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

def test_legacy_profile_reproduces_original_constants():
    br = bg.get_profile(None)
    assert br.code == "BR" and br.f_hz == 60.0 and br.mv_kv == 13.8 and br.lv_kv == 0.127
    assert br.phase_mode == "graph_consistent"
    # identical to the original calculate_line_params for 138 kV
    p = regions.line_params_for_voltage(138.0, br)
    x = 0.002471 * 138.0 ** 2 / 100.0
    assert math.isclose(p["x_ohm_per_km"], x) and math.isclose(p["r_ohm_per_km"], x / 9.1)


@pytest.mark.parametrize("code,mv,hv,ehv", [
    ("FR", 20.0, (63, 90), (225, 400)),
    ("DE", 20.0, (110,), (220, 380)),
    ("IT", 15.0, (132, 150), (220, 380)),
    ("UK", 11.0, (33, 66, 132), (275, 400)),
])
def test_european_profiles(code, mv, hv, ehv):
    p = bg.get_profile(code)
    assert p.f_hz == 50.0 and p.lv_kv == 0.4 and math.isclose(p.lv_ln_kv, 0.23)
    assert p.mv_kv == mv and tuple(p.hv_kv_options) == hv and tuple(p.ehv_kv_options) == ehv
    assert p.phase_mode == "european"
    for t in p.line_std_types.values():
        net = pp.create_empty_network()
        regions.register_std_types(net, p)
        assert pp.std_type_exists(net, t, element="line"), t


def test_snap_and_parse_voltages():
    assert parse_voltages_kv("225000;63000") == [225.0, 63.0]
    assert parse_voltages_kv(["20000", "400000"]) == [400.0, 20.0]
    assert parse_voltages_kv("20 kV") == [20.0]
    fr = bg.get_profile("FR")
    assert regions.snap_voltage(220.0, fr.all_transmission_kv) == 225.0
    assert regions.snap_voltage(5.0, fr.all_transmission_kv) is None


def test_trafo_selection_and_classes():
    fr = bg.get_profile("FR")
    assert regions.select_mv_lv_trafo(150.0, fr)["sn_mva"] == 0.25    # 150/0.8 = 188 -> 250 kVA
    assert regions.select_mv_lv_trafo(5000.0, fr)["sn_mva"] == 1.0    # capped at largest
    t = regions.trafo_params_for_voltages(63.0, 20.0, fr)
    assert t["sn_mva"] == 40.0
    t = regions.trafo_params_for_voltages(400.0, 225.0, fr)
    assert t["sn_mva"] == 600.0
    assert regions.classify_voltage_kv(20, fr) == "mv" and regions.classify_voltage_kv(400, fr) == "ehv"


# ---------------------------------------------------------------------------
# Distribution topology
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("radius", [150.0, 250.0, 500.0])
def test_secondary_placement_respects_radius(street_grid, radius):
    H, T, root = street_grid
    pl = place_secondary_substations(T, root, radius, street_graph=H)
    assert set(pl["area"]) == set(T.nodes)                 # every node supplied
    lv = nx.Graph()
    lv.add_edges_from(pl["lv_edges"])
    lv.add_nodes_from(pl["secondaries"])
    for s in pl["secondaries"]:
        members = [n for n, a in pl["area"].items() if a == s]
        sub = nx.Graph()
        sub.add_nodes_from(members)
        sub.add_edges_from((u, v, {"length": L}) for (u, v), L in pl["lv_edges"].items()
                           if pl["area"][u] == s)
        assert nx.is_tree(sub)                             # radial & connected LV network
        d = nx.single_source_dijkstra_path_length(sub, s, weight="length")
        # merged left-overs (<= 2 nodes) may exceed the radius by up to 2 street segments
        assert max(d.values()) <= radius + 2 * 70.0 + 1e-9
    sizes = pd.Series(pl["area"]).value_counts()
    assert len(pl["secondaries"]) == 1 or sizes.min() >= 3


def test_european_feeder_power_flow(street_grid):
    H, T, root = street_grid
    net = bg.build_european_feeder(T, root, profile="FR", street_graph=H)
    assert net.f_hz == 50.0
    assert set(net.bus.voltage_level) == {"mv", "lv"}
    assert np.allclose(net.bus.vn_kv[net.bus.voltage_level == "mv"], 20.0)
    assert np.allclose(net.bus.vn_kv[net.bus.voltage_level == "lv"], 0.4)
    assert (net.trafo.vector_group == "Dyn").all()
    assert set(net.line.std_type[net.line.voltage_level == "lv"]) == {"BT_Al_3x240+95_souterrain"}
    assert (net.bus.n_customers[net.bus.voltage_level == "lv"] >= 1).all()
    # radial: each level is a forest, whole net is a tree (trafos included)
    import pandapower.topology as top
    g = top.create_nxgraph(net)
    assert nx.is_tree(nx.Graph(g))
    for b in net.bus.index[net.bus.voltage_level == "lv"]:
        pp.create_load(net, b, p_mw=0.002 * net.bus.at[b, "n_customers"] * 0.4, q_mvar=0.0005)
    pp.runpp(net)
    assert net.converged
    assert net.res_bus.vm_pu.min() > 0.9
    assert net.res_trafo.loading_percent.max() < 120


def test_rural_feeder_uses_overhead_types(street_grid):
    H, T, root = street_grid
    T2 = T.copy()
    for u, v in T2.edges:
        T2[u][v]["length"] = 400.0
    net = bg.build_european_feeder(T2, root, profile="FR")
    assert set(net.line.std_type[net.line.voltage_level == "mv"]) == {"HTA_Almelec_148_aerien"}
    assert set(net.line.std_type[net.line.voltage_level == "lv"]) == {"BT_Torsade_3x70+54.6_aerien"}


def test_legacy_leaf_method_still_available(street_grid):
    H, T, root = street_grid
    net = bg.build_european_feeder(T, root, profile="DE", method="leaf")
    assert (net.bus.voltage_level == "lv").any() and len(net.trafo) > 0


def test_multi_feeder_distribution(street_grid):
    H, T, root = street_grid
    # two feeders: split the mesh in halves, each radialised from its own primary
    left = H.subgraph([n for n in H if n[0] < 6]).copy()
    right = H.subgraph([n for n in H if n[0] >= 6]).copy()
    forest = nx.Graph()
    for G, r in ((left, (2, 6)), (right, (9, 6))):
        forest.add_nodes_from(G.nodes(data=True))
        forest.add_edges_from((u, v, {"length": 70.0}) for u, v in nx.bfs_edges(G, r))
    net = bg.build_european_distribution(forest, {(2, 6): [63.0, 20.0], (9, 6): [90.0, 15.0]}, "FR")
    assert len(net.ext_grid) == 2
    assert sorted(net.bus.vn_kv[net.bus.role == "primary"]) == [15.0, 20.0]


# ---------------------------------------------------------------------------
# Transmission
# ---------------------------------------------------------------------------

def _toy_transmission():
    """Two 225 kV stations with a 63 kV branch, OSM-like attributes."""
    G = nx.MultiGraph()
    pts = {"A": (2.30, 48.80), "A63": (2.3005, 48.8003), "B": (2.50, 48.90), "C": (2.36, 48.86)}
    for k, (x, y) in pts.items():
        G.add_node(k, x=x, y=y)
    G.add_edge("A", "B", voltage="225000", circuits="2", power="line", length=15000.0)
    G.add_edge("A63", "C", voltage="63000", power="line", length=8000.0)
    G.add_edge("A", "B", voltage="400000;225000", circuits="2", power="line", length=15000.0)
    return G


def test_transmission_layer_and_connection(street_grid):
    H, T, root = street_grid
    net = bg.build_european_feeder(T, root, profile="FR", street_graph=H)
    net, bus_map = build_transmission_layer(net, _toy_transmission(), "FR", station_radius_m=100)
    kvs = sorted({k[1] for k in bus_map})
    assert kvs == [63.0, 225.0, 400.0]
    # station A has 400/225/63 -> 2 coupling transformers; B has 400/225 -> 1
    assert (net.trafo.voltage_level == "ehv/hv").sum() == 3
    net = connect_distribution_to_transmission(net, bus_map, "FR")
    hvmv = net.trafo[net.trafo.voltage_level == "hv/mv"]
    assert len(hvmv) == 1 and hvmv.vn_hv_kv.iloc[0] == 63.0 and hvmv.vn_lv_kv.iloc[0] == 20.0
    assert len(net.ext_grid) == 0
    slack = [b for (s, kv), b in bus_map.items() if kv == 400.0][0]
    pp.create_ext_grid(net, slack)
    for b in net.bus.index[net.bus.voltage_level == "lv"]:
        pp.create_load(net, b, p_mw=0.003, q_mvar=0.001)
    pp.runpp(net)
    assert net.converged and net.res_bus.vm_pu.min() > 0.9


# ---------------------------------------------------------------------------
# Reliability calibration & customer aggregation
# ---------------------------------------------------------------------------

def test_reliability_calibration_hits_targets():
    rng = np.random.default_rng(0)
    f = rng.poisson(3.0, size=(400, 200)).astype(float)
    d = np.where(rng.random((400, 200)) < 0.7, rng.weibull(1.5, (400, 200)) * 4.0, 0.0)
    f2, d2 = calibrate_reliability_samples(f, d, target_saifi=0.8, target_saidi=64.0, rng=1)
    assert np.allclose(f2, np.round(f2))
    assert abs(f2.mean() - 0.8) < 0.05
    assert abs(d2[d2 > 0].mean() - 80.0) < 1e-6
    f3, _ = calibrate_reliability_samples(f, d, target_saifi=6.0, rng=1)
    assert abs(f3.mean() - 6.0) < 0.1


def test_customer_aggregation():
    ph = np.zeros((5, 3), dtype=int)                     # all phase A
    pw = np.zeros((5, 3, 3))
    pw[..., 0] = 4.0
    n = np.array([1, 4, 100])
    ph2, pw2 = _aggregate_customers(ph, pw, n, np.ones(3, bool))
    assert ph2[0, 0] == 0 and ph2[0, 1] == 6 and ph2[0, 2] == 6
    tot = pw2.sum(-1)[0]
    assert math.isclose(tot[0], 4.0)
    assert math.isclose(tot[2], 4.0 * 100 * (0.2 + 0.8 / 10))
    # coincidence on the whole LV network: two buses of 50 customers = one of 100
    ph3, pw3 = _aggregate_customers(ph[:, :2], pw[:, :2], np.array([50, 50]), np.ones(2, bool),
                                    group=np.array(["a", "a"]))
    assert math.isclose(pw3.sum(-1)[0].sum(), 4.0 * 100 * (0.2 + 0.8 / 10))
    share = pw2[0, 2] / tot[2]
    assert share[0] < 0.45 and share[1] > 0.25                       # unbalance shrinks


# ---------------------------------------------------------------------------
# Open-data loaders (mocked HTTP)
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, data, code=200):
        self._d, self.status_code = data, code

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(str(self.status_code))


class _Session:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params))
        for k, v in self.routes.items():
            if url.endswith(k):
                return _Resp(v)
        return _Resp({}, 404)


def _line(coords, **props):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords}, "properties": props}


def _pt(x, y, **props):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [x, y]}, "properties": props}


def _fc(*f):
    return {"type": "FeatureCollection", "features": list(f)}


def _enedis_layers():
    x0, y0 = 2.35, 48.85
    dx = 0.0007
    hta = _fc(*[_line([[x0 + i * dx, y0], [x0 + (i + 1) * dx, y0]]) for i in range(6)])
    bt = []
    for k in (2, 5):  # two postes along the HTA line, each with a small BT comb
        xs = x0 + k * dx
        bt.append(_line([[xs, y0], [xs, y0 + dx]]))
        bt.append(_line([[xs, y0 + dx], [xs, y0 + 2 * dx]]))
        bt.append(_line([[xs, y0 + dx], [xs + dx / 2, y0 + dx]]))
    return dict(hta_souterrain=hta, hta_aerien=_fc(), bt_souterrain=_fc(*bt[:4]), bt_aerien=_fc(*bt[4:]),
                postes_hta_bt=_fc(_pt(x0 + 2 * dx, y0), _pt(x0 + 5 * dx, y0)),
                postes_source=_fc(_pt(x0, y0)))


def test_opendatasoft_client_and_cache(tmp_path):
    from bayesgrid.data.opendatasoft import OpendatasoftClient, bbox_where
    s = _Session({"/catalog/datasets/reseau-hta": {"fields": [{"name": "geo_shape"}]},
                  "/catalog/datasets/reseau-hta/exports/geojson": _fc(_line([[0, 0], [1, 1]]))})
    c = OpendatasoftClient("enedis", cache_dir=str(tmp_path), session=s)
    assert c.resolve(["does-not-exist", "reseau-hta"]) == "reseau-hta"
    where = bbox_where(dict(north=48.9, south=48.8, east=2.4, west=2.3))
    fc = c.export_geojson("reseau-hta", where=where)
    assert len(fc["features"]) == 1
    n = len(s.calls)
    c.export_geojson("reseau-hta", where=where)                     # cached
    assert len(s.calls) == n
    url, params = s.calls[-1]
    assert url == "https://data.enedis.fr/api/explore/v2.1/catalog/datasets/reseau-hta/exports/geojson"
    assert params["where"].startswith("in_bbox(geo_shape, 48.8, 2.3, 48.9, 2.4")


def test_enedis_real_topology_network():
    from bayesgrid.data.enedis import build_enedis_network, enedis_structure_stats
    layers = _enedis_layers()
    net = build_enedis_network(layers, profile="FR")
    assert len(net.trafo) == 2 and len(net.ext_grid) == 1
    assert set(net.line.std_type[net.line.voltage_level == "lv"]) == {
        "BT_Al_3x240+95_souterrain", "BT_Torsade_3x70+54.6_aerien"}
    zones = compute_european_zones(net)
    assert zones["power_zone"].max() <= 9
    for b in net.bus.index[net.bus.voltage_level == "lv"]:
        pp.create_load(net, b, p_mw=0.01, q_mvar=0.003)
    pp.runpp(net)
    assert net.converged
    st = enedis_structure_stats(layers)
    assert len(st["per_poste"]) == 2 and 0.0 < st["underground_share_bt"] < 1.0
    assert st["lv_radius_median_m"] > 50


def test_rte_graph_feeds_transmission_layer():
    from bayesgrid.data.rte import rte_transmission_graph
    layers = dict(lignes_aeriennes=_fc(_line([[2.30, 48.80], [2.50, 48.90]], tension="225kV"),
                                       _line([[2.30, 48.80], [2.36, 48.86]], tension="63kV"),
                                       _line([[2.36, 48.86], [2.40, 48.87]], tension="HORS TENSION")),
                  lignes_souterraines=_fc(_line([[2.50, 48.90], [2.51, 48.91]], tension="400 kV")))
    G = rte_transmission_graph(layers)
    assert sorted(d["voltage"] for *_, d in G.edges(data=True)) == ["225000", "400000", "63000"]
    net = pp.create_empty_network(f_hz=50)
    net, bus_map = build_transmission_layer(net, G, "FR")
    assert {k[1] for k in bus_map} == {63.0, 225.0, 400.0}


def test_reliability_targets_from_table():
    from bayesgrid.data.enedis import reliability_targets_from_table
    dur = pd.DataFrame({"annee": [2022, 2023, 2023], "code_departement": ["75", "75", "13"],
                        "duree_moyenne_coupure_min": [30.0, 25.0, 70.0]})
    frq = pd.DataFrame({"annee": [2023], "code_departement": ["75"], "frequence_moyenne": [0.4]})
    t = reliability_targets_from_table(dur, frq, filters={"annee": 2023, "code_departement": "75"})
    assert t == {"saidi": 25.0, "saifi": 0.4}


# ---------------------------------------------------------------------------
# SimBench tables
# ---------------------------------------------------------------------------

@requires_simbench
def test_simbench_training_tables():
    from bayesgrid.data.simbench_data import simbench_training_tables
    bus, line = simbench_training_tables(["1-LV-rural1--0-sw", "1-MV-semiurb--0-sw"], profile="DE")
    assert {"hop_distance_normalized", "phases", "P_A", "P_B", "P_C"} <= set(bus.columns)
    assert bus.hop_distance_normalized.between(0, 1).all()
    assert set(bus.phases) <= {"A", "B", "C", "AB", "BC", "CA", "ABC"}
    assert {"mv", "lv"} <= set(line.level)
    df = bg.preprocess_power_and_phase_data(bus, n_discrete=10)
    assert df[3] >= 1


# ---------------------------------------------------------------------------
# Bayesian generation + export (needs pymc + trained European traces)
# ---------------------------------------------------------------------------

@requires_eu_traces
def test_generate_and_export_european(street_grid, tmp_path):
    H, T, root = street_grid
    net = bg.build_european_feeder(T, root, profile="FR", street_graph=H)
    out = bg.generate_european_samples(net, n_samples=4, profile="FR", include_reliability=False,
                                       output_prefix=str(tmp_path / "fr"), random_seed=1)
    lv = (net.bus.voltage_level == "lv").values
    assert out["power"].shape == (4, len(net.bus), 3)
    assert (out["power"][:, ~lv] == 0).all() and (out["power"][:, lv].sum(-1) > 0).all()
    assert out["r"].shape == (4, len(net.line))
    assert (out["r"] > 0).all() and (out["x"] > 0).all()
    files = bg.save_synthetic_network(net, str(tmp_path / "fr_bus_power_and_phase_SAMPLES.csv"), None, None,
                                      str(tmp_path / "fr_line_impedance_SAMPLES.csv"), str(tmp_path / "pp"),
                                      format="pandapower", profile="FR")
    assert len(files) == 4
    n0 = pp.from_json(files[0])
    pp.runpp(n0)
    assert n0.converged and n0.f_hz == 50
    dss = bg.save_european_network(net, out, str(tmp_path / "dss"), fmt="opendss", profile="FR",
                                   samples_to_write=[0])
    txt = open(dss[0]).read()
    assert "Set DefaultBaseFrequency=50" in txt and "basefreq=50" in txt
    assert "conns=[delta wye]" in txt and "kv=0.2309" in txt


@requires_pymc
def test_trace_io_roundtrip(tmp_path):
    import arviz as az
    import xarray as xr
    post = xr.Dataset({"mu": (("chain", "draw"), np.random.randn(2, 10))})
    obs = xr.Dataset({"y": (("bus",), np.arange(5))})
    idata = az.InferenceData(posterior=post, observed_data=obs)
    p = bg.save_trace(idata, str(tmp_path / "t.nc"), prefer="dir")
    back = bg.load_trace(p)
    assert np.allclose(back.posterior.mu.values, post.mu.values)
    assert (back.observed_data.y.values == np.arange(5)).all()


# ---------------------------------------------------------------------------
# Local OSM extract -> whole system (no internet)
# ---------------------------------------------------------------------------

def _write_osm(path):
    """Tiny OSM XML: 8x8 street mesh, an untagged substation next to the end of
    a 110 kV line (-> primary), a kiosk far from it (-> secondary), a plant."""
    nid = 1
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6">']
    grid = {}
    for i in range(8):
        for j in range(8):
            grid[(i, j)] = nid
            lines.append(f'<node id="{nid}" lat="{48.0 + j * 0.0008:.6f}" lon="{11.0 + i * 0.0011:.6f}"/>')
            nid += 1
    wid = 1000
    for j in range(8):
        nds = "".join(f'<nd ref="{grid[(i, j)]}"/>' for i in range(8))
        lines.append(f'<way id="{wid}">{nds}<tag k="highway" v="residential"/></way>')
        wid += 1
    for i in range(8):
        nds = "".join(f'<nd ref="{grid[(i, j)]}"/>' for j in range(8))
        lines.append(f'<way id="{wid}">{nds}<tag k="highway" v="residential"/></way>')
        wid += 1
    # 110 kV line: three towers ending next to the substation at the mesh corner
    towers = []
    for k, (la, lo) in enumerate([(47.97, 10.97), (47.985, 10.985), (47.9995, 10.9995)]):
        lines.append(f'<node id="{nid}" lat="{la}" lon="{lo}"><tag k="power" v="tower"/></node>')
        towers.append(nid)
        nid += 1
    nds = "".join(f'<nd ref="{t}"/>' for t in towers)
    lines.append(f'<way id="{wid}">{nds}<tag k="power" v="line"/><tag k="voltage" v="110000"/></way>')
    lines.append(f'<node id="{nid}" lat="48.0000" lon="11.0000"><tag k="power" v="sub_station"/></node>')
    lines.append(f'<node id="{nid + 1}" lat="48.0050" lon="11.0070"><tag k="power" v="substation"/></node>')
    lines.append(f'<node id="{nid + 2}" lat="47.975" lon="10.975"><tag k="power" v="plant"/>'
                 f'<tag k="plant:source" v="hydro"/><tag k="plant:output:electricity" v="12 MW"/></node>')
    lines.append("</osm>")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def test_local_osm_extract_whole_system(tmp_path):
    from bayesgrid.osm_local import read_osm
    p = str(tmp_path / "mini.osm")
    _write_osm(p)
    ext = read_osm(p)
    G = ext.street_graph()
    assert len(G) == 64 and all("coords" in d for *_, d in G.edges(data=True))
    assert len(ext.substations()) == 2 and len(ext.plants()) == 1
    net, info = bg.create_european_network(None, osm_file=p, profile="DE", transmission_radius=6000)
    # the substation at the line end is the primary, the kiosk is not
    assert len(info["substations"]) == 1
    assert set(net.bus.voltage_level) == {"lv", "mv", "hv"}
    assert (net.trafo.voltage_level == "hv/mv").sum() == 1 and len(net.gen) == 1
    assert len(net.ext_grid) == 1 and net.bus.at[net.ext_grid.bus.iloc[0], "vn_kv"] == 110.0
    assert net.line.geo.notna().all()
    for b in net.bus.index[net.bus.voltage_level == "lv"]:
        pp.create_load(net, b, p_mw=0.003 * net.bus.at[b, "n_customers"] ** 0.5, q_mvar=0.0)
    pp.runpp(net)
    assert net.converged and net.res_bus.vm_pu.min() > 0.9
    import matplotlib
    matplotlib.use("Agg")
    ax = bg.plot_european_network(net)
    assert ax is not None
