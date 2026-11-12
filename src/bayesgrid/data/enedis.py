"""
French distribution open data: Enedis (data.enedis.fr) and Agence ORE
(opendata.agenceore.fr, all French DSOs).

Enedis publishes, under the Licence Ouverte / Etalab 2.0, the geometry of its
HTA (20 kV) and BT (400/230 V) networks (aerial and underground lines), the
HTA/BT substations ("postes de distribution publique"), the HV/MV primary
substations ("postes source") and quality-of-supply indicators.  Electrical
parameters (cross-sections, loads, phases) are **not** published.

This module turns those data into:

1. a *real-topology* French MV/LV pandapower grid
   (:func:`build_enedis_network`) whose parameters are then sampled with the
   European Bayesian models; and
2. calibration statistics for a :class:`~bayesgrid.regions.GridProfile`
   (:func:`enedis_structure_stats`: LV radius per substation, share of
   underground cable, substation density), and reliability targets
   (:func:`fetch_enedis_reliability`).

Dataset identifiers change from time to time; every function accepts a
``dataset_id`` override and :class:`~bayesgrid.data.opendatasoft.OpendatasoftClient.resolve`
falls back to a catalog search.
"""

from __future__ import annotations

import math
import warnings
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from .opendatasoft import OpendatasoftClient, bbox_where

__all__ = [
    "ENEDIS_DATASETS", "ORE_DATASETS", "fetch_enedis_layers", "geojson_lines_to_graph",
    "build_enedis_network", "enedis_structure_stats", "fetch_enedis_reliability",
    "reliability_targets_from_table", "haversine_m",
]

#: Candidate dataset ids (first existing one is used) + search terms.
ENEDIS_DATASETS = {
    "hta_aerien": (["reseau-hta"], ["lignes aériennes HTA"]),
    "hta_souterrain": (["reseau-souterrain-hta"], ["lignes souterraines HTA"]),
    "bt_aerien": (["reseau-bt"], ["lignes aériennes BT"]),
    "bt_souterrain": (["reseau-souterrain-bt"], ["lignes souterraines BT"]),
    "postes_hta_bt": (["poste-electrique"], ["postes HTA/BT"]),
    "postes_source": (["poste-source"], ["postes source"]),
    "reliability_duration": (["duree-moyenne-de-coupure-par-client-bt", "critere-b"],
                             ["durée moyenne de coupure par client BT", "critère B"]),
    "reliability_frequency": (["frequence-moyenne-de-coupure-par-client-bt"],
                              ["fréquence moyenne de coupure par client BT"]),
}

#: Same layers on the Agence ORE portal (all French DSOs, incl. ELDs).
ORE_DATASETS = {
    "hta_aerien": (["reseau-aerien-moyenne-tension-hta"], ["réseau aérien moyenne tension"]),
    "hta_souterrain": (["reseau-souterrain-moyenne-tension-hta"], ["réseau souterrain moyenne tension"]),
    "bt_aerien": (["reseau-aerien-basse-tension-bt"], ["réseau aérien basse tension"]),
    "bt_souterrain": (["reseau-souterrain-basse-tension-bt"], ["réseau souterrain basse tension"]),
    "postes_hta_bt": (["postes-de-distribution-publique-postes-htabt"], ["postes de distribution publique"]),
    "postes_source": (["postes-source"], ["postes source"]),
    "htb_aerien": (["reseau-aerien-haute-tension-htb"], ["réseau aérien haute tension"]),
}


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def fetch_enedis_layers(bbox: Dict[str, float], portal: str = "enedis",
                        layers: Iterable[str] = ("hta_aerien", "hta_souterrain", "bt_aerien",
                                                 "bt_souterrain", "postes_hta_bt", "postes_source"),
                        client: Optional[OpendatasoftClient] = None, geo_field: str = "geo_shape",
                        dataset_ids: Optional[Dict[str, str]] = None) -> Dict[str, Dict]:
    """Download the network layers inside ``bbox`` (``dict(north, south,
    east, west)``) as GeoJSON FeatureCollections keyed by layer name."""
    client = client or OpendatasoftClient(portal)
    table = ENEDIS_DATASETS if portal == "enedis" else ORE_DATASETS
    dataset_ids = dataset_ids or {}
    out = {}
    for layer in layers:
        ids, terms = table[layer]
        ds = dataset_ids.get(layer) or client.resolve(ids, terms)
        fields = []
        try:
            fields = client.dataset_fields(ds)
        except Exception:
            pass
        gf = geo_field if (not fields or geo_field in fields) else \
            next((f for f in ("geo_shape", "geo_point_2d", "geom", "geometry") if f in fields), geo_field)
        out[layer] = client.export_geojson(ds, where=bbox_where(bbox, gf))
        print(f"{layer}: {len(out[layer].get('features', []))} features from '{ds}'")
    return out


# ---------------------------------------------------------------------------
# GeoJSON -> graph
# ---------------------------------------------------------------------------

def _iter_lines(geom):
    t = geom.get("type")
    if t == "LineString":
        yield geom["coordinates"]
    elif t == "MultiLineString":
        for c in geom["coordinates"]:
            yield c
    elif t == "GeometryCollection":
        for g in geom.get("geometries", []):
            yield from _iter_lines(g)


def _point(geom) -> Optional[Tuple[float, float]]:
    if not geom:
        return None
    t = geom.get("type")
    if t == "Point":
        return tuple(geom["coordinates"][:2])
    coords = []
    if t == "Polygon":
        coords = geom["coordinates"][0]
    elif t == "MultiPolygon":
        coords = geom["coordinates"][0][0]
    elif t in ("LineString", "MultiLineString"):
        coords = [c for line in _iter_lines(geom) for c in line]
    if not coords:
        return None
    arr = np.asarray(coords, dtype=float)[:, :2]
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def geojson_lines_to_graph(collections: Iterable[Tuple[Dict, Dict]], snap_m: float = 1.0,
                           keep_vertices: bool = False) -> nx.Graph:
    """Build an undirected graph from GeoJSON line layers.

    Args:
        collections: iterable of ``(feature_collection, edge_attrs)``; the
            attributes (e.g. ``dict(level='mv', kind='aerien')``) are stored on
            every edge of that layer.
        snap_m: endpoints closer than this are merged (grid snapping).
        keep_vertices: keep interior vertices as nodes (default: segments are
            collapsed to one edge per LineString with its full length).

    Nodes carry ``x`` (lon) / ``y`` (lat); edges carry ``length`` (m) plus the
    layer attributes and the feature properties under ``props``.
    """
    G = nx.Graph()
    deg = snap_m / 111_000.0

    def key(lon, lat):
        return (round(lon / deg), round(lat / deg)) if deg > 0 else (lon, lat)

    for fc, attrs in collections:
        for f in fc.get("features", []):
            geom = f.get("geometry")
            if not geom:
                continue
            for coords in _iter_lines(geom):
                pts = [tuple(c[:2]) for c in coords]
                if len(pts) < 2:
                    continue
                seg_len = [haversine_m(a[1], a[0], b[1], b[0]) for a, b in zip(pts[:-1], pts[1:])]
                if keep_vertices:
                    for (a, b), L in zip(zip(pts[:-1], pts[1:]), seg_len):
                        ka, kb = key(*a), key(*b)
                        if ka == kb:
                            continue
                        for k_, p_ in ((ka, a), (kb, b)):
                            if k_ not in G:
                                G.add_node(k_, x=p_[0], y=p_[1])
                        G.add_edge(ka, kb, length=L, props=f.get("properties", {}), **attrs)
                else:
                    ka, kb = key(*pts[0]), key(*pts[-1])
                    if ka == kb:
                        continue
                    for k_, p_ in ((ka, pts[0]), (kb, pts[-1])):
                        if k_ not in G:
                            G.add_node(k_, x=p_[0], y=p_[1])
                    L = float(sum(seg_len))
                    if not G.has_edge(ka, kb) or G[ka][kb]["length"] > L:
                        G.add_edge(ka, kb, length=L, props=f.get("properties", {}), **attrs)
    return G


def _points(fc: Optional[Dict]) -> List[Tuple[float, float, Dict]]:
    out = []
    for f in (fc or {}).get("features", []):
        p = _point(f.get("geometry"))
        if p:
            out.append((p[0], p[1], f.get("properties", {})))
    return out


def _nearest(G: nx.Graph, pts: List[Tuple[float, float]]):
    from scipy.spatial import cKDTree
    nodes = list(G.nodes)
    if not nodes or not pts:
        return [], []
    lat0 = np.mean([G.nodes[n]["y"] for n in nodes])
    k = math.cos(math.radians(lat0))
    xy = np.array([[G.nodes[n]["x"] * k, G.nodes[n]["y"]] for n in nodes])
    q = np.array([[p[0] * k, p[1]] for p in pts])
    d, i = cKDTree(xy).query(q)
    return [nodes[j] for j in i], (d * 111_000.0).tolist()


# ---------------------------------------------------------------------------
# Real-topology network
# ---------------------------------------------------------------------------

def build_enedis_network(layers: Dict[str, Dict], profile="FR", snap_m: float = 1.0,
                         max_attach_m: float = 150.0):
    """Build a pandapower MV/LV network from Enedis/ORE layers.

    * HTA lines -> MV graph, radialised from the postes source (shortest-path
      forest, as in ``partition_and_radialize``).  If no poste source lies in
      the area, every MV component is fed from its node nearest to the
      area-wide centroid of HTA lines.
    * each poste HTA/BT -> MV/LV transformer between its nearest HTA node and
      its nearest BT node (rating from :func:`select_mv_lv_trafo` and the BT
      length it supplies);
    * BT lines -> LV networks, each BT component radialised from the poste
      that feeds it.
    * Line std types follow the profile (aerial vs underground).
    """
    import pandapower as pp
    from ..european import _add_bus, _ensure_columns, _set
    from ..regions import get_profile, register_std_types, select_mv_lv_trafo

    prof = get_profile(profile)
    G_mv = geojson_lines_to_graph([(layers.get("hta_aerien", {}), dict(level="mv", kind="aerien")),
                                   (layers.get("hta_souterrain", {}), dict(level="mv", kind="souterrain"))],
                                  snap_m=snap_m)
    G_lv = geojson_lines_to_graph([(layers.get("bt_aerien", {}), dict(level="lv", kind="aerien")),
                                   (layers.get("bt_souterrain", {}), dict(level="lv", kind="souterrain"))],
                                  snap_m=snap_m)
    sources = _points(layers.get("postes_source"))
    postes = _points(layers.get("postes_hta_bt"))

    net = pp.create_empty_network(name=f"Enedis real topology ({prof.code})", f_hz=prof.f_hz)
    register_std_types(net, prof)
    _ensure_columns(net)

    # --- MV ------------------------------------------------------------------
    roots = set()
    if len(G_mv):
        src_nodes, src_d = _nearest(G_mv, [(p[0], p[1]) for p in sources])
        roots = {n for n, d in zip(src_nodes, src_d) if d <= 5 * max_attach_m}
        for comp in nx.connected_components(G_mv):
            if not roots & comp:
                sub = G_mv.subgraph(comp)
                deg = dict(sub.degree())
                roots.add(max(deg, key=deg.get))
        _, paths = nx.multi_source_dijkstra(G_mv, roots, weight="length")
        forest = nx.Graph()
        forest.add_nodes_from(G_mv.nodes(data=True))
        for n, path in paths.items():
            if len(path) >= 2:
                forest.add_edge(path[-2], path[-1], **G_mv[path[-2]][path[-1]])
    else:
        forest = nx.Graph()
    mv_bus = {}
    root_of = {}
    for comp in nx.connected_components(nx.Graph(forest)):
        r = next((n for n in comp if n in roots), None)
        for n in comp:
            root_of[n] = r
    for n, d in forest.nodes(data=True):
        role = "primary" if n in roots else "network"
        mv_bus[n] = _add_bus(net, prof.mv_kv, f"MV_{n[0]}_{n[1]}", d["x"], d["y"], voltage_level="mv",
                             role=role, feeder=str(root_of.get(n)), lv_area="", osm_node=str(n))
    for u, v, d in forest.edges(data=True):
        typ = prof.line_std_types["mv_urban" if d.get("kind") == "souterrain" else "mv_rural"]
        li = pp.create_line(net, mv_bus[u], mv_bus[v], length_km=max(d["length"], 1.0) / 1000.0, std_type=typ,
                            name=f"HTA_{d.get('kind', '')}")
        _set(net.line, li, voltage_level="mv", feeder=str(root_of.get(u)), lv_area="")
    for r in roots:
        if r in mv_bus:
            pp.create_ext_grid(net, mv_bus[r], vm_pu=1.0, name=f"PosteSource_{r}", s_sc_max_mva=500.0,
                               rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)

    # --- postes HTA/BT + BT ------------------------------------------------------
    if postes and len(G_lv):
        lv_nodes, lv_d = _nearest(G_lv, [(p[0], p[1]) for p in postes])
        mv_nodes, mv_d = _nearest(forest, [(p[0], p[1]) for p in postes]) if len(forest) else ([], [])
        poste_at = {}
        for k, (lvn, dl) in enumerate(zip(lv_nodes, lv_d)):
            if dl <= max_attach_m and lvn not in poste_at:
                poste_at[lvn] = k
        # Assign every BT node to the nearest poste along BT cables.
        dist, owner = nx.multi_source_dijkstra(G_lv, set(poste_at), weight="length")
        lv_bus = {}
        for n, d in G_lv.nodes(data=True):
            if n not in owner:
                continue
            s = owner[n][0]
            lv_bus[n] = _add_bus(net, prof.lv_kv, f"LV_{n[0]}_{n[1]}", d["x"], d["y"], voltage_level="lv",
                                 role="secondary_lv" if n == s else "network", feeder="",
                                 lv_area=str(s), osm_node=str(n))
        lv_len = defaultdict(float)
        for n, path in owner.items():
            if len(path) < 2:
                continue
            u, v = path[-2], path[-1]
            d = G_lv[u][v]
            typ = prof.line_std_types["lv_urban" if d.get("kind") == "souterrain" else "lv_rural"]
            li = pp.create_line(net, lv_bus[u], lv_bus[v], length_km=max(d["length"], 1.0) / 1000.0,
                                std_type=typ, name=f"BT_{d.get('kind', '')}")
            _set(net.line, li, voltage_level="lv", feeder="", lv_area=str(path[0]))
            lv_len[path[0]] += d["length"] / 1000.0
        density = prof.customers_per_km_urban
        from ..european import _assign_customers
        _assign_customers(net, list(lv_bus.values()), density)
        for lvn, k in poste_at.items():
            if not mv_nodes or mv_d[k] > max_attach_m * 3:
                warnings.warn(f"Poste {k} has no HTA connection within range; left as LV island.")
                continue
            mvn = mv_nodes[k]
            peak = prof.peak_kw(max(density * max(lv_len[lvn], 0.05), 1.0)) / prof.power_factor
            tp = select_mv_lv_trafo(peak, prof)
            ti = pp.create_transformer_from_parameters(net, mv_bus[mvn], lv_bus[lvn], vn_hv_kv=prof.mv_kv,
                                                       vn_lv_kv=prof.lv_kv, shift_degree=150,
                                                       vector_group="Dyn", name=f"Poste_{k}", **tp)
            _set(net.trafo, ti, voltage_level="mv/lv")
            net.bus.at[mv_bus[mvn], "role"] = "secondary_mv" if net.bus.at[mv_bus[mvn], "role"] != "primary" \
                else "primary"
            feeder = net.bus.at[mv_bus[mvn], "feeder"]
            area = net.bus.index[net.bus.lv_area == str(lvn)]
            net.bus.loc[area, "feeder"] = feeder
            net.line.loc[net.line.lv_area == str(lvn), "feeder"] = feeder
    # Drop LV islands without a transformer (no supply).
    import pandapower.topology as top
    g = top.create_nxgraph(net)
    keep = set()
    for b in net.ext_grid.bus:
        keep |= set(nx.node_connected_component(g, b))
    drop = list(set(net.bus.index) - keep)
    if drop:
        from ..european import _drop_buses
        _drop_buses(net, drop)
    print(f"Enedis network: {len(net.bus)} buses ({(net.bus.voltage_level == 'lv').sum()} LV), "
          f"{len(net.line)} lines, {len(net.trafo)} postes HTA/BT, {len(net.ext_grid)} sources.")
    return net


def enedis_structure_stats(layers: Dict[str, Dict], snap_m: float = 1.0, max_attach_m: float = 150.0) -> Dict:
    """Calibration statistics from real Enedis/ORE data in an area.

    Returns a dict with a per-poste DataFrame (``radius_m`` = longest BT
    cable path from the poste, ``bt_km``) and aggregate values: median and
    90th percentile LV radius, underground share of HTA and BT, poste
    density per km of BT.  Use them to tune ``lv_radius_*_m`` and
    ``customers_per_km_*`` of a profile.
    """
    G_lv = geojson_lines_to_graph([(layers.get("bt_aerien", {}), dict(kind="aerien")),
                                   (layers.get("bt_souterrain", {}), dict(kind="souterrain"))], snap_m=snap_m)
    postes = _points(layers.get("postes_hta_bt"))
    rows = []
    if postes and len(G_lv):
        nodes, d = _nearest(G_lv, [(p[0], p[1]) for p in postes])
        seeds = {n for n, dd in zip(nodes, d) if dd <= max_attach_m}
        dist, owner = nx.multi_source_dijkstra(G_lv, seeds, weight="length")
        by = defaultdict(list)
        for n, path in owner.items():
            by[path[0]].append(dist[n])
        for s, ds in by.items():
            rows.append(dict(poste_node=s, radius_m=max(ds), n_nodes=len(ds)))
    per = pd.DataFrame(rows)

    def share(a, b):
        la = sum(dd["length"] for *_, dd in geojson_lines_to_graph([(layers.get(a, {}), {})]).edges(data=True))
        lb = sum(dd["length"] for *_, dd in geojson_lines_to_graph([(layers.get(b, {}), {})]).edges(data=True))
        return (lb / (la + lb) if la + lb > 0 else np.nan), (la + lb) / 1000.0

    sh_mv, km_mv = share("hta_aerien", "hta_souterrain")
    sh_lv, km_lv = share("bt_aerien", "bt_souterrain")
    return dict(per_poste=per,
                lv_radius_median_m=float(per.radius_m.median()) if len(per) else np.nan,
                lv_radius_p90_m=float(per.radius_m.quantile(0.9)) if len(per) else np.nan,
                underground_share_hta=sh_mv, underground_share_bt=sh_lv,
                hta_km=km_mv, bt_km=km_lv,
                postes_per_bt_km=(len(postes) / km_lv) if km_lv else np.nan)


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------

def fetch_enedis_reliability(kind: str = "duration", where: Optional[str] = None,
                             client: Optional[OpendatasoftClient] = None,
                             dataset_id: Optional[str] = None) -> pd.DataFrame:
    """Download Enedis quality-of-supply indicators per area as a DataFrame.

    ``kind='duration'`` -> "Durée moyenne de coupure par client BT"
    (critère B, minutes/customer/year); ``kind='frequency'`` -> "Fréquence
    moyenne de coupure par client BT".  Inspect the columns and pass the
    relevant ones to :func:`reliability_targets_from_table`.
    """
    client = client or OpendatasoftClient("enedis")
    ids, terms = ENEDIS_DATASETS["reliability_duration" if kind == "duration" else "reliability_frequency"]
    ds = dataset_id or client.resolve(ids, terms)
    return pd.DataFrame(client.export_records(ds, where=where))


def reliability_targets_from_table(df_duration: pd.DataFrame, df_frequency: Optional[pd.DataFrame] = None,
                                   filters: Optional[Dict] = None, duration_col: Optional[str] = None,
                                   frequency_col: Optional[str] = None) -> Dict[str, float]:
    """Turn Enedis indicator tables into ``dict(saidi=..., saifi=...)`` for
    :func:`bayesgrid.european.calibrate_reliability_samples`.

    ``filters`` (e.g. ``{'annee': 2023, 'code_departement': '75'}``) select
    rows; the value columns are guessed if not given (first numeric column
    containing 'duree'/'critere'/'temps' resp. 'frequence'/'nombre').
    """
    def pick(df, col, keys):
        d = df
        for k, v in (filters or {}).items():
            if k in d.columns:
                d = d[d[k].astype(str) == str(v)]
        if col is None:
            num = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
            col = next((c for c in num if any(k in c.lower() for k in keys)), num[0] if num else None)
        if col is None or d.empty:
            raise ValueError("Could not determine the indicator column; pass it explicitly.")
        return float(pd.to_numeric(d[col], errors="coerce").mean())

    out = dict(saidi=pick(df_duration, duration_col, ("duree", "durée", "critere", "temps")))
    if df_frequency is not None:
        out["saifi"] = pick(df_frequency, frequency_col, ("frequence", "fréquence", "nombre"))
    return out
