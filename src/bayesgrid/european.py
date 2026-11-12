"""
European synthetic transmission + distribution grids.

This module turns street graphs (OpenStreetMap or any NetworkX graph with
``x``/``y`` node coordinates and ``length`` edge attributes in metres) into
European-style grids:

* **MV level** (10-36 kV, three-phase three-wire) radial feeders from HV/MV
  primary substations ("postes source", "Umspannwerke").
* **MV/LV secondary substations** placed so that every LV network stays
  within a maximum feeder radius (European LV networks are short and
  three-phase, unlike North-American single-phase secondaries).
* **LV level** 400/230 V three-phase four-wire networks.  Customers may be
  single- or three-phase at the service connection.
* **HV/EHV transmission** from OSM ``power=line|cable`` data snapped to the
  ENTSO-E voltage classes of the selected country, with substations
  clustered so that different voltage levels are coupled by transformers.

Bayesian parameters (power/phase, R/X, reliability) are sampled per level
with :func:`generate_european_samples`.

Typical use::

    import bayesgrid as bg
    net, info = bg.create_european_network((48.8566, 2.3522), query_type="point",
                                           dist=1500, profile="FR")
    data = bg.generate_european_samples(net, n_samples=100, profile="FR",
                                        output_prefix="paris")
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import defaultdict, deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import pandapower as pp

from .regions import (
    GridProfile,
    get_profile,
    line_params_for_voltage,
    register_std_types,
    select_mv_lv_trafo,
    snap_voltage,
    trafo_params_for_voltages,
)

__all__ = [
    "estimate_is_urban",
    "place_secondary_substations",
    "build_european_feeder",
    "build_european_distribution",
    "create_european_network",
    "osm_transmission_graph",
    "build_transmission_layer",
    "connect_distribution_to_transmission",
    "build_european_transmission",
    "compute_european_zones",
    "generate_european_samples",
    "calibrate_reliability_samples",
    "apply_sample_to_pandapower",
    "parse_voltages_kv",
]


# ===========================================================================
# Small helpers
# ===========================================================================

def _geo(x: float, y: float) -> str:
    return json.dumps({"type": "Point", "coordinates": [float(x), float(y)]})


def _ensure_columns(net) -> None:
    for col, default in (("voltage_level", ""), ("role", ""), ("feeder", ""),
                         ("lv_area", ""), ("osm_node", "")):
        if col not in net.bus.columns:
            net.bus[col] = default
    for col, default in (("voltage_level", ""), ("feeder", ""), ("lv_area", "")):
        if col not in net.line.columns:
            net.line[col] = default
    if "voltage_level" not in net.trafo.columns:
        net.trafo["voltage_level"] = ""


def _add_bus(net, vn_kv, name, x, y, **tags) -> int:
    idx = pp.create_bus(net, vn_kv=float(vn_kv), name=str(name), geodata=(float(x), float(y)))
    net.bus.at[idx, "geo"] = _geo(x, y)
    for k, v in tags.items():
        if k not in net.bus.columns:
            net.bus[k] = ""
        net.bus.at[idx, k] = v
    return idx


def _line_geo(net, li, coords) -> None:
    """Store the street/route geometry of a line (list of (lon, lat))."""
    if coords is None or len(coords) < 2:
        return
    if "geo" not in net.line.columns:
        net.line["geo"] = None
    net.line.at[li, "geo"] = json.dumps({"type": "LineString",
                                         "coordinates": [[float(x), float(y)] for x, y in coords]})


def _drop_buses(net, buses):
    f = getattr(pp, "drop_buses", None) or pp.toolbox.drop_buses
    f(net, buses)


def _select_subnet(net, buses):
    f = getattr(pp, "select_subnet", None) or pp.toolbox.select_subnet
    return f(net, buses)


def _set(df, idx, **tags):
    for k, v in tags.items():
        if k not in df.columns:
            df[k] = ""
        df.at[idx, k] = v


def _simple_graph(G) -> nx.Graph:
    """Collapse a (Multi)Graph to a simple undirected graph keeping the
    shortest parallel edge and node attributes."""
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        L = float(d.get("length", 100.0) or 100.0)
        if H.has_edge(u, v) and H[u][v]["length"] <= L:
            continue
        H.add_edge(u, v, **{**d, "length": L})
    return H


def parse_voltages_kv(tag) -> List[float]:
    """Parse an OSM ``voltage`` tag (``"225000;63000"``, ``"20 kV"``,
    lists produced by osmnx simplification ...) into kV values."""
    if tag is None:
        return []
    if isinstance(tag, (list, tuple, set)):
        out = []
        for t in tag:
            out.extend(parse_voltages_kv(t))
        return sorted(set(out), reverse=True)
    if isinstance(tag, float) and np.isnan(tag):
        return []
    s = str(tag).replace(",", ".")
    vals = []
    for part in re.split(r"[;/|]", s):
        nums = re.findall(r"\d+(?:\.\d+)?", part)
        if not nums:
            continue
        v = float(nums[0])
        if "kv" in part.lower():
            pass
        elif v >= 1000:
            v = v / 1000.0
        vals.append(v)
    return sorted(set(vals), reverse=True)


def _parse_power_mw(tag) -> Optional[float]:
    if tag is None or (isinstance(tag, float) and np.isnan(tag)):
        return None
    s = str(tag).strip().lower().replace(",", ".")
    m = re.match(r"([\d.]+)\s*(gw|mw|kw|w)?", s)
    if not m:
        return None
    v = float(m.group(1))
    unit = m.group(2) or "mw"
    return v * {"gw": 1000.0, "mw": 1.0, "kw": 1e-3, "w": 1e-6}[unit]


def _hop_from(G: nx.Graph, source) -> Dict:
    return nx.single_source_shortest_path_length(G, source)


# ===========================================================================
# 1. Distribution topology
# ===========================================================================

def estimate_is_urban(G, profile: Optional[object] = None) -> bool:
    """Classify a street graph as urban/rural from its median edge length."""
    prof = get_profile(profile)
    lengths = [float(d.get("length", 0.0) or 0.0) for _, _, d in G.edges(data=True)]
    if not lengths:
        return True
    return float(np.median(lengths)) <= prof.urban_median_edge_m


def place_secondary_substations(tree, root, radius_m: float, street_graph=None,
                                min_area_nodes: int = 3) -> Dict:
    """Place MV/LV secondary substations on a radial street tree.

    Classic greedy radius cover on a tree: repeatedly take the uncovered
    node farthest (in cable length) from the primary substation, walk up
    towards the primary as far as possible while staying within
    ``radius_m``, put a secondary substation there and give it every still
    unassigned node reachable through unassigned streets within
    ``radius_m`` (LV networks may extend in any street direction, also
    "upstream").  Every LV network is connected and satisfies
    ``max cable path (secondary -> customer) <= radius_m``; the number of
    transformers is close to minimal, which mimics European planning.

    If ``street_graph`` (the meshed street graph the tree was cut from) is
    given, LV networks grow along *all* streets of the feeder area – not only
    along the MV tree – and are returned as their own radial shortest-path
    trees (``lv_edges``).  This is closer to reality: MV and LV cables are
    two different radial layers laid in the same street mesh.

    Returns a dict with:
        ``secondaries`` – nodes hosting an MV/LV substation;
        ``area`` – node -> secondary node that supplies it at LV;
        ``mv_nodes`` / ``mv_edges`` – the MV network (union of paths from the
        primary to every secondary); ``parent`` – BFS parent map;
        ``lv_edges`` – dict ``(u, v) -> length`` of LV branches (only with
        ``street_graph``).
    """
    import heapq
    T = _simple_graph(tree)
    S = None
    if street_graph is not None:
        S = _simple_graph(street_graph.subgraph(T.nodes))
        for u, v, d in T.edges(data=True):  # make sure tree edges exist
            if not S.has_edge(u, v):
                S.add_edge(u, v, **d)
    if root not in T:
        raise ValueError("root is not part of the tree")
    depth = nx.single_source_dijkstra_path_length(T, root, weight="length")
    parent = {root: None}
    for u, v in nx.bfs_edges(T, root):
        parent[v] = u

    area: Dict = {}
    lv_edges: Dict = {}
    G_lv = S if S is not None else T
    secondaries = set()
    for u in sorted(T.nodes, key=lambda n: -depth.get(n, 0.0)):
        if u in area:
            continue
        # climb towards the primary through unassigned nodes within radius
        c, dist = u, 0.0
        while parent[c] is not None:
            p = parent[c]
            step = T[c][p]["length"]
            if p in area or dist + step > radius_m:
                break
            dist += step
            c = p
        secondaries.add(c)
        # grow the LV area from c through unassigned nodes
        best = {c: 0.0}
        pred = {c: None}
        heap = [(0.0, c)]
        while heap:
            d, x = heapq.heappop(heap)
            if d > best.get(x, np.inf) or x in area:
                continue
            area[x] = c
            if pred[x] is not None:
                lv_edges[(pred[x], x)] = G_lv[pred[x]][x]["length"]
            for y in G_lv.neighbors(x):
                nd = d + G_lv[x][y]["length"]
                if y not in area and nd <= radius_m and nd < best.get(y, np.inf):
                    best[y] = nd
                    pred[y] = x
                    heapq.heappush(heap, (nd, y))

    # Merge tiny LV networks (left-overs of the greedy cover) into a
    # neighbouring LV network: a real planner would not install a transformer
    # for one or two street nodes.  The merged network may exceed the radius
    # by at most the length of the merged left-over (< min_area_nodes segments,
    # each link shorter than radius/2); isolated farms behind long roads keep
    # their own small pole-mounted transformer, as in reality.
    if min_area_nodes > 1:
        sizes = defaultdict(int)
        for n_, a_ in area.items():
            sizes[a_] += 1
        for s_ in sorted(secondaries, key=lambda x: sizes[x]):
            if sizes[s_] >= min_area_nodes or len(secondaries) <= 1:
                continue
            members = [n_ for n_, a_ in area.items() if a_ == s_]
            best_ = None
            for m in members:
                for y in G_lv.neighbors(m):
                    a_ = area.get(y)
                    L = G_lv[m][y]["length"]
                    if a_ is not None and a_ != s_ and sizes[a_] >= sizes[s_] and L <= 0.5 * radius_m:
                        if best_ is None or L < best_[0]:
                            best_ = (L, y, m, a_)
            if best_ is None:
                continue
            L, y, m, a_ = best_
            # re-root the small network at m and hang it below y
            sub = nx.Graph()
            sub.add_nodes_from(members)
            sub.add_edges_from((u, v) for (u, v) in lv_edges if area[u] == s_ and area[v] == s_)
            for (u, v) in [e for e in lv_edges if area[e[0]] == s_]:
                del lv_edges[(u, v)]
            lv_edges[(y, m)] = L
            for u, v in nx.bfs_edges(sub, m):
                lv_edges[(u, v)] = G_lv[u][v]["length"]
            for n_ in members:
                area[n_] = a_
            sizes[a_] += sizes[s_]
            sizes[s_] = 0
            secondaries.discard(s_)

    mv_nodes = {root}
    mv_edges = set()
    for s_ in secondaries:
        v = s_
        while v is not None and v != root:
            p = parent[v]
            mv_nodes.add(v)
            mv_edges.add((p, v))
            v = p
    out = dict(secondaries=secondaries, area=area, mv_nodes=mv_nodes,
               mv_edges=mv_edges, parent=parent, graph=T)
    if S is not None:
        out["lv_edges"] = lv_edges
        out["street"] = S
    return out


def _leaf_rule(tree, root) -> Dict:
    """Legacy rule (``apply_voltage_levels``): degree-1 chains become LV."""
    T = _simple_graph(tree)
    parent = dict(nx.bfs_predecessors(T, root))
    parent[root] = None
    lv = set()
    for leaf in [n for n in T if T.degree(n) == 1 and n != root]:
        path = nx.shortest_path(T, root, leaf)[::-1]
        for n in path:
            if n == root or T.degree(n) > 2:
                break
            lv.add(n)
    secondaries = {parent[n] for n in lv if parent[n] not in lv}
    area = {}
    for n in nx.bfs_tree(T, root):
        if n in lv:
            p = parent[n]
            area[n] = p if p in secondaries and p not in lv else area.get(p)
        elif n in secondaries:
            area[n] = n
    mv_nodes = set(T.nodes) - lv
    mv_edges = {(parent[v], v) for v in mv_nodes if parent[v] is not None}
    # Secondary node keeps an LV bus only for its LV children.
    return dict(secondaries=secondaries, area=area, mv_nodes=mv_nodes,
                mv_edges=mv_edges, parent=parent, graph=T, lv_only=lv)


def build_european_feeder(tree, root, profile: Optional[object] = "EU", net=None,
                          mv_kv: Optional[float] = None, urban: Optional[bool] = None,
                          lv_radius_m: Optional[float] = None, feeder_id: Optional[str] = None,
                          create_ext_grid: bool = True, method: Optional[str] = None,
                          street_graph=None):
    """Convert one radial street tree into a two-level MV/LV pandapower net.

    Args:
        tree: NetworkX graph (radial) with node ``x``/``y`` and edge
            ``length`` (m).
        root: node of the HV/MV primary substation.
        profile: grid profile code or :class:`GridProfile`.
        net: existing pandapower net to append to (multi-feeder systems).
        mv_kv: MV voltage of this feeder (default ``profile.mv_kv``).
        urban: force urban/rural line types and LV radius (default:
            estimated from the median street length).
        lv_radius_m: override the LV feeder radius.
        feeder_id: label stored in ``bus.feeder`` (default: root id).
        create_ext_grid: add an external grid at the MV busbar.
        method: ``'radius'`` (default for Europe) or ``'leaf'`` (legacy).
        street_graph: optional meshed street graph; LV networks then follow
            all streets of the feeder area (see
            :func:`place_secondary_substations`).

    Returns:
        pandapower net.  Extra columns: ``bus.voltage_level`` (lv/mv),
        ``bus.role`` (primary, secondary_mv, secondary_lv, network),
        ``bus.feeder``, ``bus.lv_area``, ``bus.osm_node``;
        ``line.voltage_level``; ``trafo.voltage_level`` ('mv/lv').
    """
    prof = get_profile(profile)
    mv_kv = float(mv_kv or prof.mv_kv)
    lv_kv = prof.lv_kv
    if net is None:
        net = pp.create_empty_network(name=f"bayesgrid {prof.code}", f_hz=prof.f_hz)
    register_std_types(net, prof)
    _ensure_columns(net)

    if urban is None:
        urban = estimate_is_urban(tree, prof)
    radius = lv_radius_m or (prof.lv_radius_urban_m if urban else prof.lv_radius_rural_m)
    method = method or prof.secondary_substation_method
    placement = place_secondary_substations(tree, root, radius, street_graph=street_graph) \
        if method == "radius" else _leaf_rule(tree, root)
    T = placement["graph"]
    area = placement["area"]
    mv_nodes = placement["mv_nodes"]
    mv_edges = placement["mv_edges"]
    secondaries = placement["secondaries"]
    lv_only = placement.get("lv_only")

    zone = "urban" if urban else "rural"
    mv_type = prof.line_std_types[f"mv_{zone}"]
    lv_type = prof.line_std_types[f"lv_{zone}"]
    feeder_id = str(root if feeder_id is None else feeder_id)

    mv_bus, lv_bus = {}, {}
    for n in T.nodes:
        x, y = T.nodes[n].get("x", 0.0), T.nodes[n].get("y", 0.0)
        if n in mv_nodes:
            role = "primary" if n == root else ("secondary_mv" if n in secondaries else "network")
            mv_bus[n] = _add_bus(net, mv_kv, f"MV_{n}", x, y, voltage_level="mv", role=role,
                                 feeder=feeder_id, lv_area="", osm_node=str(n))
        a = area.get(n)
        has_lv = a is not None and (lv_only is None or n in lv_only or n in secondaries)
        if has_lv:
            role = "secondary_lv" if n in secondaries else "network"
            lv_bus[n] = _add_bus(net, lv_kv, f"LV_{n}", x, y, voltage_level="lv", role=role,
                                 feeder=feeder_id, lv_area=str(a), osm_node=str(n))

    # --- lines -------------------------------------------------------------
    lv_len = defaultdict(float)
    for u, v, d in T.edges(data=True):
        L = max(float(d["length"]), 1.0) / 1000.0
        if (u, v) in mv_edges or (v, u) in mv_edges:
            li = pp.create_line(net, mv_bus[u], mv_bus[v], length_km=L, std_type=mv_type,
                                name=f"MVL_{u}_{v}")
            _set(net.line, li, voltage_level="mv", feeder=feeder_id, lv_area="")
            _line_geo(net, li, d.get("coords"))
        if "lv_edges" in placement:
            continue
        au, av = area.get(u), area.get(v)
        if u in lv_bus and v in lv_bus and au == av and au is not None:
            li = pp.create_line(net, lv_bus[u], lv_bus[v], length_km=L, std_type=lv_type,
                                name=f"LVL_{u}_{v}")
            _set(net.line, li, voltage_level="lv", feeder=feeder_id, lv_area=str(au))
            _line_geo(net, li, d.get("coords"))
            lv_len[au] += L
    for (u, v), length in placement.get("lv_edges", {}).items():
        L = max(float(length), 1.0) / 1000.0
        a = area[u]
        li = pp.create_line(net, lv_bus[u], lv_bus[v], length_km=L, std_type=lv_type, name=f"LVL_{u}_{v}")
        _set(net.line, li, voltage_level="lv", feeder=feeder_id, lv_area=str(a))
        sg = placement.get("street")
        if sg is not None and sg.has_edge(u, v):
            _line_geo(net, li, sg[u][v].get("coords"))
        lv_len[a] += L

    # --- customers per LV bus (half the incident LV cable length) ---------
    density = prof.customers_per_km_urban if urban else prof.customers_per_km_rural
    _assign_customers(net, list(lv_bus.values()), density)

    # --- MV/LV transformers -----------------------------------------------
    for s in secondaries:
        if s not in lv_bus or s not in mv_bus:
            continue
        area_buses = [lv_bus[n] for n, a in area.items() if a == s and n in lv_bus]
        customers = float(net.bus.loc[area_buses, "n_customers"].sum()) if area_buses else 1.0
        peak_kva = prof.peak_kw(customers) / prof.power_factor
        tp = select_mv_lv_trafo(peak_kva, prof)
        ti = pp.create_transformer_from_parameters(
            net, hv_bus=mv_bus[s], lv_bus=lv_bus[s], vn_hv_kv=mv_kv, vn_lv_kv=lv_kv,
            shift_degree=150, vector_group="Dyn", name=f"TR_MVLV_{s}", **tp)
        _set(net.trafo, ti, voltage_level="mv/lv")

    if create_ext_grid:
        pp.create_ext_grid(net, bus=mv_bus[root], vm_pu=1.0, name=f"Primary_{feeder_id}",
                           s_sc_max_mva=500.0, rx_max=0.1, x0x_max=1.0, r0x0_max=0.1)
    return net


def _assign_customers(net, lv_buses, density_per_km: float, max_edge_km: float = 0.25) -> None:
    """Store ``bus.n_customers``: customers along the streets around a bus
    (half of each incident LV cable x density, at least 1).  Only the first
    ``max_edge_km`` of a street counts: long rural roads between hamlets are
    not lined with houses."""
    if "n_customers" not in net.bus.columns:
        net.bus["n_customers"] = 0
    lv = set(lv_buses)
    acc = defaultdict(float)
    ln = net.line[net.line.from_bus.isin(lv) | net.line.to_bus.isin(lv)]
    for fb, tb, L in zip(ln.from_bus.values, ln.to_bus.values, ln.length_km.values):
        L = min(L, max_edge_km)
        acc[fb] += 0.5 * L
        acc[tb] += 0.5 * L
    for b in lv:
        net.bus.at[b, "n_customers"] = int(max(1, round(density_per_km * acc.get(b, 0.0))))


def _coincidence(k, g_inf: float = 0.2):  # same law as GridProfile.peak_kw
    """Simultaneity factor for ``k`` customers (Velander-type)."""
    k = np.maximum(np.asarray(k, dtype=float), 1.0)
    return g_inf + (1.0 - g_inf) / np.sqrt(k)


def build_european_distribution(G_forest, sub_node_map: Dict, profile: Optional[object] = "EU",
                                urban: Optional[bool] = None, lv_radius_m: Optional[float] = None,
                                min_feeder_nodes: int = 2, street_graph=None):
    """Multi-feeder version: one feeder per connected component of
    ``G_forest`` rooted at the primary substation in ``sub_node_map``
    (``{osm_node: [voltages_kV]}``).  The MV level of each primary is taken
    from its OSM ``voltage`` tag when that value is a legitimate MV level of
    the profile, otherwise ``profile.mv_kv``."""
    prof = get_profile(profile)
    net = pp.create_empty_network(name=f"bayesgrid {prof.code} multi-feeder", f_hz=prof.f_hz)
    register_std_types(net, prof)
    _ensure_columns(net)
    if urban is None:
        urban = estimate_is_urban(G_forest, prof)
    subs = set(sub_node_map)
    n_feeders = 0
    for comp in nx.connected_components(nx.Graph(G_forest)):
        roots = [r for r in comp if r in subs]
        if not roots or len(comp) < min_feeder_nodes:
            continue
        root = roots[0]
        mv_candidates = [snap_voltage(v, prof.mv_kv_options, rel_tol=0.1) for v in sub_node_map.get(root, [])]
        mv_candidates = [v for v in mv_candidates if v]
        mv_kv = max(mv_candidates) if mv_candidates else prof.mv_kv
        tree = G_forest.subgraph(comp).copy()
        build_european_feeder(tree, root, prof, net=net, mv_kv=mv_kv, urban=urban,
                              lv_radius_m=lv_radius_m, street_graph=street_graph)
        n_feeders += 1
    print(f"Built {n_feeders} European feeders: {len(net.bus)} buses, {len(net.line)} lines, "
          f"{len(net.trafo)} MV/LV transformers.")
    return net


# ---------------------------------------------------------------------------
# OSM access (lazy imports so the rest of the module works without osmnx)
# ---------------------------------------------------------------------------

def _ox():
    import osmnx as ox
    for tag in ("voltage", "power", "circuits", "cables", "frequency", "name", "line"):
        if tag not in ox.settings.useful_tags_way:
            ox.settings.useful_tags_way = list(ox.settings.useful_tags_way) + [tag]
    return ox


def _features(query, query_type, tags, dist):
    ox = _ox()
    if query_type == "city":
        return ox.features_from_place(query, tags)
    if query_type == "point":
        return ox.features_from_point(query, tags, dist=dist)
    if query_type == "address":
        return ox.features_from_address(query, tags, dist=dist)
    if query_type == "bbox":
        return ox.features_from_bbox((query["west"], query["south"], query["east"], query["north"]), tags)
    raise ValueError("query_type must be 'city', 'point', 'address' or 'bbox'")


def classify_substations(records: Iterable[Dict], profile="EU", hv_lines=None,
                         untagged_max_dist_m: float = 300.0) -> Tuple[List[Dict], List[Dict]]:
    """Split substation records (``coords``, ``voltages``, ``kind``) into
    HV/MV primaries and MV/LV secondaries.

    Primaries are ``substation=distribution`` or untyped substations whose
    voltages include an MV level or whose highest voltage is a
    sub-transmission (HV) class.  ``substation=minor_distribution`` (MV/LV) and
    LV-only records are secondaries.  Pure EHV / traction / industrial /
    converter stations are excluded.

    Many substations in OSM carry no ``voltage`` tag; a large share of them are
    MV/LV kiosks.  If ``hv_lines`` (a power-line graph) is given, an untagged
    substation is a primary only if an HV/EHV line ends within
    ``untagged_max_dist_m`` of it, otherwise it is treated as a secondary.
    """
    prof = get_profile(profile)
    prim, sec = [], []
    ends = None
    if hv_lines is not None and len(hv_lines):
        from scipy.spatial import cKDTree
        pts = [(d["x"], d["y"]) for n, d in hv_lines.nodes(data=True)]
        k = math.cos(math.radians(np.mean([p[1] for p in pts])))
        ends = (cKDTree([(x * k, y) for x, y in pts]), k)
    hv_top = max(prof.hv_kv_options or (150,)) * 1.1
    for rec in records:
        volts = rec.get("voltages") or []
        kind = str(rec.get("kind", "") or "").lower()
        if kind == "minor_distribution" or (volts and max(volts) < 1.0):
            sec.append(rec)
            continue
        if kind in ("transmission", "converter", "traction", "industrial"):
            continue
        has_mv = any(v <= 45 for v in volts)
        if not volts and ends is not None and kind != "distribution":
            lat, lon = rec["coords"]
            d, _ = ends[0].query((lon * ends[1], lat))
            (prim if d * 111_000.0 <= untagged_max_dist_m else sec).append(rec)
            continue
        if volts and max(volts) < 45:   # MV-only substation (switching / MV/LV)
            sec.append(rec)
            continue
        if not volts or has_mv or max(volts) <= hv_top:
            prim.append(rec)
    return prim, sec


def fetch_osm_substation_records(query, query_type="point", dist=1000) -> List[Dict]:
    """Raw substation records from live OSM."""
    try:
        gdf = _features(query, query_type, {"power": "substation"}, dist)
    except Exception as e:
        warnings.warn(f"No substations fetched: {e}")
        return []
    recs = []
    for idx, row in gdf.iterrows():
        geom = row.geometry
        c = geom.centroid if geom.geom_type != "Point" else geom
        recs.append(dict(osm_id=idx, coords=(c.y, c.x), voltages=parse_voltages_kv(row.get("voltage")),
                         kind=str(row.get("substation", "") or "").lower(), name=row.get("name", "")))
    return recs


def fetch_osm_primary_substations(query, query_type="point", dist=1000, profile="EU", hv_lines=None):
    """Return ``(primaries, secondaries)`` from live OSM (see
    :func:`classify_substations`)."""
    return classify_substations(fetch_osm_substation_records(query, query_type, dist), profile, hv_lines)


def _hav_m(lat1, lon1, lat2, lon2) -> float:
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def _kmeans_nodes(G, k: int, iters: int = 30, seed: int = 0):
    """``k`` graph nodes at the centres of a k-means partition of the nodes
    (weighted by incident street length)."""
    nodes = list(G.nodes)
    xy = np.array([[G.nodes[n]["x"], G.nodes[n]["y"]] for n in nodes])
    w = np.array([sum(d.get("length", 1.0) for *_, d in G.edges(n, data=True)) + 1e-6 for n in nodes])
    if k <= 1:
        c = (xy * w[:, None]).sum(0) / w.sum()
        return _nearest_nodes(G, [c[0]], [c[1]])
    rng = np.random.default_rng(seed)
    cent = xy[rng.choice(len(xy), size=k, replace=False, p=w / w.sum())]
    for _ in range(iters):
        lab = np.argmin(((xy[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
        for j in range(k):
            m = lab == j
            if m.any():
                cent[j] = (xy[m] * w[m, None]).sum(0) / w[m].sum()
    return list(dict.fromkeys(_nearest_nodes(G, cent[:, 0], cent[:, 1])))


def _nearest_nodes(G, lons, lats):
    """Nearest graph node for each (lon, lat) – no osmnx needed."""
    from scipy.spatial import cKDTree
    nodes = list(G.nodes)
    lat0 = float(np.mean([G.nodes[n]["y"] for n in nodes]))
    k = math.cos(math.radians(lat0))
    tree = cKDTree([[G.nodes[n]["x"] * k, G.nodes[n]["y"]] for n in nodes])
    _, idx = tree.query(np.column_stack([np.asarray(lons) * k, np.asarray(lats)]))
    return [nodes[i] for i in np.atleast_1d(idx)]


def _assemble(G_raw, records, prof, urban, lv_radius_m, include_transmission, G_trans, generators,
              transmission_radius, query_point, include_generators, min_primary_spacing_m=500.0):
    from .multi_feeder_grid_generator import partition_and_radialize

    primaries, _sec = classify_substations(records, prof, hv_lines=G_trans)
    # Several OSM objects often describe one station (busbars, transformer
    # bays, old/new tagging): merge primaries closer than min_primary_spacing_m.
    merged: List[Dict] = []
    for p in sorted(primaries, key=lambda r: -len(r.get("voltages") or [])):
        lat, lon = p["coords"]
        if all(_hav_m(lat, lon, q["coords"][0], q["coords"][1]) > min_primary_spacing_m for q in merged):
            merged.append(p)
    primaries = merged
    sub_node_map: Dict = {}
    if primaries:
        nodes = _nearest_nodes(G_raw, [p["coords"][1] for p in primaries], [p["coords"][0] for p in primaries])
        for n, p in zip(nodes, primaries):
            sub_node_map.setdefault(n, []).extend(p["voltages"] or [prof.mv_kv])
        print(f"{len(primaries)} primary substation(s) found -> {len(sub_node_map)} MV feeder root(s).")
    else:
        street_km = sum(d.get("length", 0.0) for *_, d in G_raw.edges(data=True)) / 1000.0
        k = max(1, int(round(street_km / prof.street_km_per_primary)))
        print(f"No tagged primary substation in the area; placing {k} synthetic primary "
              f"substation(s) ({street_km:.0f} km of streets, {prof.mv_kv:g} kV).")
        for n in _kmeans_nodes(G_raw, k):
            sub_node_map[n] = [prof.mv_kv]
    G_forest, valid = partition_and_radialize(nx.MultiGraph(G_raw), list(sub_node_map))
    sub_node_map = {k: sorted(set(v)) for k, v in sub_node_map.items() if k in valid}
    net = build_european_distribution(G_forest, sub_node_map, prof, urban=urban, lv_radius_m=lv_radius_m,
                                      street_graph=nx.Graph(G_raw))
    info = dict(forest=G_forest, substations=sub_node_map, profile=prof, transmission_graph=None,
                street_graph=G_raw)
    if include_transmission:
        net, G_t = build_european_transmission(
            net, profile=prof, dist_radius=transmission_radius, query_point=query_point, G_trans=G_trans,
            include_generators=include_generators, generators=generators)
        info["transmission_graph"] = G_t
    return net, info


def create_european_network(query, query_type="point", dist=1000, profile="EU",
                            urban: Optional[bool] = None, lv_radius_m: Optional[float] = None,
                            include_transmission: bool = True, transmission_radius: Optional[float] = None,
                            include_generators: bool = True, network_type: str = "drive",
                            osm_file: Optional[str] = None):
    """Whole transmission + distribution grid for a region from OpenStreetMap.

    Same workflow as the original bayesgrid (``create_multi_feeder_network`` +
    ``apply_voltage_levels`` + ``build_transmission_generation_network``) with
    European conventions:

    1. street graph of the region;
    2. HV/MV primary substations from OSM (fallback: graph centre);
    3. topological partition into one radial MV feeder per primary;
    4. MV/LV secondary substations + LV networks (:func:`build_european_feeder`);
    5. HV/EHV transmission lines, station transformers and power plants
       around the region (:func:`build_european_transmission`).

    Args:
        query: place name / address (``query_type='city'|'address'``),
            ``(lat, lon)`` (``'point'``) or ``dict(north, south, east, west)``
            (``'bbox'``).
        osm_file: optional local OSM XML extract (``.osm[.gz|.bz2]``).  The
            region is then cut from the file (``point`` + ``dist`` or ``bbox``;
            ``query=None`` uses the whole file) and no internet is needed.

    Returns ``(net, info)``; ``info`` holds the radial forest, the primary
    substation map, the street graph and the transmission graph.
    """
    prof = get_profile(profile)
    t_radius = transmission_radius or max(5 * dist, 10000)
    if osm_file is not None:
        from .osm_local import bbox_around, read_osm
        ext = read_osm(osm_file)
        if query is None:
            bbox = ext.bounds()
        elif query_type == "bbox":
            bbox = query
        elif query_type == "point":
            bbox = bbox_around(query[0], query[1], dist)
        else:
            raise ValueError("With osm_file use query_type 'point' or 'bbox' (or query=None).")
        G_raw = ext.street_graph(bbox)
        records = ext.substations(bbox)
        qp = ((bbox["north"] + bbox["south"]) / 2, (bbox["east"] + bbox["west"]) / 2)
        tb = bbox_around(qp[0], qp[1], t_radius)
        G_trans = ext.power_line_graph(tb) if include_transmission else None
        gens = ext.plants(tb) if include_generators else []
        print(f"OSM extract: {len(G_raw)} street nodes, {len(records)} substations, "
              f"{0 if G_trans is None else G_trans.number_of_edges()} power lines, {len(gens)} plants.")
        return _assemble(G_raw, records, prof, urban, lv_radius_m, include_transmission, G_trans, gens,
                         t_radius, qp, include_generators)

    from .grid_generator import get_osm_graph
    G_raw = nx.Graph(get_osm_graph(query, query_type, dist, network_type=network_type))
    for u, v, d in G_raw.edges(data=True):
        d["length"] = float(d.get("length", 100.0) or 100.0)
        geom = d.pop("geometry", None)
        if geom is not None and hasattr(geom, "coords"):
            d["coords"] = [tuple(c[:2]) for c in geom.coords]
    records = fetch_osm_substation_records(query, query_type, dist)
    xs = [d["x"] for _, d in G_raw.nodes(data=True)]
    ys = [d["y"] for _, d in G_raw.nodes(data=True)]
    qp = (float(np.mean(ys)), float(np.mean(xs)))
    G_trans = osm_transmission_graph(qp, t_radius) if include_transmission else None
    return _assemble(G_raw, records, prof, urban, lv_radius_m, include_transmission, G_trans, None,
                     t_radius, qp, include_generators)


# ===========================================================================
# 2. Transmission layer
# ===========================================================================

def osm_transmission_graph(query_point: Tuple[float, float], dist_radius: float = 10000,
                           include_cables: bool = True):
    """Fetch OSM ``power=line`` (and ``cable``) ways around ``query_point``
    as an undirected graph.  Railway traction lines (16.7 Hz) are removed."""
    ox = _ox()
    flt = '["power"~"line|cable"]' if include_cables else '["power"="line"]'
    try:
        G = ox.graph_from_point(query_point, dist=dist_radius, custom_filter=flt,
                                simplify=True, retain_all=True)
    except Exception as e:
        warnings.warn(f"No transmission lines found: {e}")
        return nx.MultiGraph()
    G = nx.MultiGraph(G.to_undirected())
    drop = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True)
            if "16.7" in str(d.get("frequency", "")) or str(d.get("frequency", "")).strip() == "0"]
    G.remove_edges_from(drop)
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    return G


def _local_xy(lat, lon, lat0, lon0):
    R = 6371000.0
    x = np.radians(np.asarray(lon) - lon0) * R * np.cos(np.radians(lat0))
    y = np.radians(np.asarray(lat) - lat0) * R
    return np.column_stack([x, y])


def _cluster_stations(G, radius_m: float, station_polygons=None) -> Dict:
    """Group transmission nodes into stations (union-find within
    ``radius_m``; optionally also by substation polygons)."""
    nodes = list(G.nodes)
    if not nodes:
        return {}
    lat = np.array([G.nodes[n]["y"] for n in nodes])
    lon = np.array([G.nodes[n]["x"] for n in nodes])
    xy = _local_xy(lat, lon, lat.mean(), lon.mean())
    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    from scipy.spatial import cKDTree
    # Only line *ends* or junctions merge: interior tower nodes of a single
    # line stay separate so long spans are not collapsed.
    terminal = np.array([len(set(G.neighbors(n))) != 2 for n in nodes])
    tidx = np.where(terminal)[0]
    if len(tidx) > 1:
        tree = cKDTree(xy[tidx])
        for a, b in tree.query_pairs(r=radius_m):
            union(tidx[a], tidx[b])
    if station_polygons is not None:
        try:
            from shapely.geometry import Point
            for poly in station_polygons:
                inside = [i for i, n in enumerate(nodes)
                          if poly.buffer(0.0005).contains(Point(lon[i], lat[i]))]
                for i in inside[1:]:
                    union(inside[0], i)
        except Exception as e:  # pragma: no cover
            warnings.warn(f"Station polygons ignored: {e}")
    return {n: f"S{find(i)}" for i, n in enumerate(nodes)}


def build_transmission_layer(net, G_trans, profile: Optional[object] = "EU",
                             station_radius_m: float = 250.0, station_polygons=None,
                             min_kv: Optional[float] = None):
    """Add OSM transmission lines to ``net``.

    One bus is created per (station, voltage) pair, every OSM way becomes a
    line with parameters of its ENTSO-E voltage class (parallel ``circuits``
    are merged), and stations with several voltage levels get transformers
    between consecutive levels.

    Returns ``(net, bus_map)`` with ``bus_map[(station, kV)] = bus index``.
    """
    prof = get_profile(profile)
    _ensure_columns(net)
    if G_trans is None or len(G_trans) == 0:
        return net, {}
    min_kv = min_kv if min_kv is not None else 0.66 * min(prof.all_transmission_kv)
    station = _cluster_stations(G_trans, station_radius_m, station_polygons)
    bus_map: Dict[Tuple[str, float], int] = {}
    coords = {}
    for n in G_trans.nodes:
        s = station[n]
        coords.setdefault(s, []).append((G_trans.nodes[n]["x"], G_trans.nodes[n]["y"]))

    def bus_for(s, kv):
        key = (s, kv)
        if key not in bus_map:
            x, y = np.mean(coords[s], axis=0)
            lvl = "ehv" if prof.ehv_kv_options and kv >= 0.9 * min(prof.ehv_kv_options) else "hv"
            bus_map[key] = _add_bus(net, kv, f"T_{s}_{kv:g}", x, y, voltage_level=lvl,
                                    role="transmission", feeder="", lv_area="", osm_node=s)
        return bus_map[key]

    n_lines = 0
    for u, v, d in G_trans.edges(data=True):
        su, sv = station[u], station[v]
        if su == sv:
            continue
        raw = parse_voltages_kv(d.get("voltage"))
        kvs = [snap_voltage(k, prof.all_transmission_kv, rel_tol=0.25) for k in raw] or \
              [prof.default_transmission_kv]
        kvs = sorted({k for k in kvs if k and k >= min_kv})
        if not kvs:
            continue
        try:
            circuits = int(re.findall(r"\d+", str(d.get("circuits", "1")))[0])
        except Exception:
            circuits = 1
        per_kv = max(1, circuits // len(kvs)) if circuits >= len(kvs) else 1
        cable = "cable" in str(d.get("power", ""))
        L = max(float(d.get("length", 500.0) or 500.0), 50.0) / 1000.0
        for kv in kvs:
            p = line_params_for_voltage(kv, prof, cable=cable, circuits=per_kv)
            li = pp.create_line_from_parameters(net, bus_for(su, kv), bus_for(sv, kv), length_km=L,
                                                name=f"TL_{u}_{v}_{kv:g}", **p)
            _line_geo(net, li, d.get("coords") or [(G_trans.nodes[u]["x"], G_trans.nodes[u]["y"]),
                                                    (G_trans.nodes[v]["x"], G_trans.nodes[v]["y"])])
            _set(net.line, li, voltage_level="ehv" if kv >= 200 else "hv", feeder="", lv_area="")
            n_lines += 1

    # Couple voltage levels inside every station.
    by_station = defaultdict(list)
    for (s, kv), b in bus_map.items():
        by_station[s].append((kv, b))
    n_tr = 0
    for s, lst in by_station.items():
        lst.sort(reverse=True)
        for (kv_h, b_h), (kv_l, b_l) in zip(lst[:-1], lst[1:]):
            tp = trafo_params_for_voltages(kv_h, kv_l, prof)
            ti = pp.create_transformer_from_parameters(net, hv_bus=b_h, lv_bus=b_l, vn_hv_kv=kv_h,
                                                       vn_lv_kv=kv_l, name=f"TR_{s}_{kv_h:g}_{kv_l:g}",
                                                       shift_degree=0, vector_group="YNyn", **tp)
            _set(net.trafo, ti, voltage_level="ehv/hv" if kv_l >= 45 else "hv/mv")
            n_tr += 1
    print(f"Transmission layer: {len(bus_map)} buses, {n_lines} lines, {n_tr} station transformers.")
    return net, bus_map


def connect_distribution_to_transmission(net, bus_map, profile: Optional[object] = "EU",
                                         max_link_km: float = 30.0):
    """Connect every HV/MV primary substation (an ``ext_grid`` on an MV bus)
    to the transmission layer through an HV bus, a short HV line and an
    HV/MV transformer.  Prefers HV (sub-transmission) classes of the
    profile; falls back to the nearest transmission bus of any level."""
    prof = get_profile(profile)
    if not bus_map:
        return net
    tb = pd.DataFrame([(k[0], k[1], b) for k, b in bus_map.items()], columns=["station", "kv", "bus"])
    xy = np.array([json.loads(net.bus.at[b, "geo"])["coordinates"] for b in tb.bus])
    tb["x"], tb["y"] = xy[:, 0], xy[:, 1]
    hv_pref = tb[tb.kv.isin(prof.hv_kv_options)]
    pool = hv_pref if len(hv_pref) else tb
    eg = net.ext_grid[net.ext_grid.bus.map(lambda b: net.bus.at[b, "voltage_level"] == "mv")]
    for eg_idx, row in eg.iterrows():
        mv_b = row.bus
        x, y = json.loads(net.bus.at[mv_b, "geo"])["coordinates"]
        d = _local_xy(pool.y.values, pool.x.values, y, x)
        dist_km = np.hypot(d[:, 0], d[:, 1]) / 1000.0
        j = int(np.argmin(dist_km))
        if dist_km[j] > max_link_km:
            warnings.warn(f"Primary {net.bus.at[mv_b, 'name']} is {dist_km[j]:.1f} km from the grid; kept as slack.")
            continue
        kv = float(pool.kv.values[j])
        tgt = int(pool.bus.values[j])
        feeder = net.bus.at[mv_b, "feeder"]
        if dist_km[j] > 0.05:
            hv_b = _add_bus(net, kv, f"HV_{feeder}", x, y, voltage_level="hv", role="primary_hv",
                            feeder=str(feeder), lv_area="", osm_node="")
            p = line_params_for_voltage(kv, prof, cable=dist_km[j] < 3.0)
            li = pp.create_line_from_parameters(net, tgt, hv_b, length_km=float(dist_km[j]),
                                                name=f"HVlink_{feeder}", **p)
            _set(net.line, li, voltage_level="hv", feeder="", lv_area="")
            _line_geo(net, li, [json.loads(net.bus.at[tgt, "geo"])["coordinates"], (x, y)])
        else:
            hv_b = tgt
        tp = trafo_params_for_voltages(kv, net.bus.at[mv_b, "vn_kv"], prof)
        ti = pp.create_transformer_from_parameters(net, hv_bus=hv_b, lv_bus=mv_b, vn_hv_kv=kv,
                                                   vn_lv_kv=float(net.bus.at[mv_b, "vn_kv"]),
                                                   name=f"TR_HVMV_{feeder}", shift_degree=150,
                                                   vector_group="YNd", **tp)
        _set(net.trafo, ti, voltage_level="hv/mv")
        net.ext_grid.drop(eg_idx, inplace=True)
    return net


def _add_generators(net, gens: Sequence[Dict], bus_map, profile):
    prof = get_profile(profile)
    if not gens or not bus_map:
        return net
    tb = pd.DataFrame([(k[0], k[1], b) for k, b in bus_map.items()], columns=["station", "kv", "bus"])
    xy = np.array([json.loads(net.bus.at[b, "geo"])["coordinates"] for b in tb.bus])
    for g in gens:
        lat, lon = g["pos"]
        d = _local_xy(xy[:, 1], xy[:, 0], lat, lon)
        dist_km = np.hypot(d[:, 0], d[:, 1]) / 1000.0
        j = int(np.argmin(dist_km))
        kv, tgt = float(tb.kv.values[j]), int(tb.bus.values[j])
        p_mw = g.get("p_mw") or 10.0
        gb = _add_bus(net, prof.gen_terminal_kv, f"G_{g['id']}", lon, lat, voltage_level="mv",
                      role="generator", feeder="", lv_area="", osm_node=str(g["id"]))
        sn = max(p_mw / 0.9, 1.0)
        tp = trafo_params_for_voltages(kv, prof.gen_terminal_kv, prof)
        tp["sn_mva"] = max(tp["sn_mva"], sn)
        hv_b = tgt
        if dist_km[j] > 0.05:
            hv_b = _add_bus(net, kv, f"GH_{g['id']}", lon, lat, voltage_level="hv", role="generator_hv",
                            feeder="", lv_area="", osm_node="")
            p = line_params_for_voltage(kv, prof)
            li = pp.create_line_from_parameters(net, tgt, hv_b, length_km=float(max(dist_km[j], 0.1)),
                                                name=f"Glink_{g['id']}", **p)
            _set(net.line, li, voltage_level="ehv" if kv >= 200 else "hv", feeder="", lv_area="")
            _line_geo(net, li, [json.loads(net.bus.at[tgt, "geo"])["coordinates"], (lon, lat)])
        ti = pp.create_transformer_from_parameters(net, hv_bus=hv_b, lv_bus=gb, vn_hv_kv=kv,
                                                   vn_lv_kv=prof.gen_terminal_kv, name=f"TR_G_{g['id']}",
                                                   shift_degree=150, vector_group="YNd", **tp)
        _set(net.trafo, ti, voltage_level="gsu")
        src = str(g.get("source", "")).lower()
        if src in ("solar", "wind", "photovoltaic"):
            pp.create_sgen(net, gb, p_mw=p_mw, q_mvar=0.0, name=f"{src}_{g['id']}", type=src)
        else:
            pp.create_gen(net, gb, p_mw=p_mw, vm_pu=1.0, name=f"{src}_{g['id']}", slack=False)
    return net


def fetch_osm_plants(query_point, dist_radius, min_mw: float = 1.0) -> List[Dict]:
    """Power plants (``power=plant``) with their rated output."""
    try:
        gdf = _features(query_point, "point", {"power": "plant"}, dist_radius)
    except Exception as e:
        warnings.warn(f"No plants fetched: {e}")
        return []
    out = []
    for idx, row in gdf.iterrows():
        p = _parse_power_mw(row.get("plant:output:electricity"))
        if p is not None and p < min_mw:
            continue
        c = row.geometry.centroid
        out.append(dict(id=str(idx[-1] if isinstance(idx, tuple) else idx), pos=(c.y, c.x), p_mw=p,
                        source=row.get("plant:source", "other")))
    return out


def build_european_transmission(dist_net, profile: Optional[object] = "EU", dist_radius: float = 10000,
                                query_point: Optional[Tuple[float, float]] = None, G_trans=None,
                                include_generators: bool = True, generators: Optional[List[Dict]] = None,
                                station_radius_m: float = 250.0):
    """Profile-aware replacement of
    :func:`bayesgrid.build_transmission_generation_network`.

    ``G_trans`` may be supplied directly (e.g. from
    :func:`bayesgrid.data.rte.rte_transmission_graph` for France); otherwise
    OSM is queried around the distribution grid.
    """
    prof = get_profile(profile)
    net = dist_net
    _ensure_columns(net)
    if query_point is None:
        pts = [json.loads(net.bus.at[b, "geo"])["coordinates"] for b in net.ext_grid.bus]
        if not pts:
            raise ValueError("Distribution net has no ext_grid (primary substation).")
        query_point = (float(np.mean([p[1] for p in pts])), float(np.mean([p[0] for p in pts])))
    if G_trans is None:
        G_trans = osm_transmission_graph(query_point, dist_radius)
    net, bus_map = build_transmission_layer(net, G_trans, prof, station_radius_m=station_radius_m)
    if not bus_map:
        warnings.warn("No transmission data; primaries stay as slack buses.")
        return net, G_trans
    net = connect_distribution_to_transmission(net, bus_map, prof)
    if include_generators:
        gens = generators if generators is not None else fetch_osm_plants(query_point, dist_radius)
        net = _add_generators(net, gens, bus_map, prof)

    # One slack per electrically separate part of the transmission grid
    # (an OSM cut-out often contains lines that only meet outside the area;
    # each part is then fed by the rest of the system through its own
    # Thevenin equivalent), placed at the highest-voltage, best-connected bus.
    # Parts without any load, primary or generator are removed.
    import pandapower.topology as top_
    mg = top_.create_nxgraph(net, include_out_of_service=False)
    deg = net.line.from_bus.value_counts().add(net.line.to_bus.value_counts(), fill_value=0)
    useful = set(net.bus.index[net.bus.voltage_level.isin(["mv", "lv"])]) | set(net.gen.bus) | set(net.sgen.bus)
    tset = set(bus_map.values())
    drop = set()
    n_slack = 0
    for comp in nx.connected_components(mg):
        if not comp & useful:
            drop |= comp
            continue
        if set(net.ext_grid.bus) & comp:
            continue
        cand = [b for b in comp if b in tset]
        if not cand:
            continue
        vmax = max(net.bus.at[b, "vn_kv"] for b in cand)
        slack = max((b for b in cand if net.bus.at[b, "vn_kv"] == vmax), key=lambda b: deg.get(b, 0))
        pp.create_ext_grid(net, bus=int(slack), vm_pu=1.0, name=f"Grid equivalent {n_slack} ({vmax:g} kV)",
                           s_sc_max_mva=20000.0 if vmax >= 200 else 5000.0, rx_max=0.1, x0x_max=1.0,
                           r0x0_max=0.1)
        n_slack += 1
    if drop:
        _drop_buses(net, list(drop))
        print(f"Removed {len(drop)} transmission buses not supplying the area.")
    print(f"{n_slack} transmission grid equivalent(s) (slack) created.")
    return net, G_trans


# ===========================================================================
# 3. Bayesian sampling on European grids
# ===========================================================================

def _feeder_graphs(net):
    import pandapower.topology as top_
    return top_.create_nxgraph(net, include_trafos=True)


def compute_european_zones(net, n_power_zones: int = 10, n_rel_zones: int = 30) -> Dict[str, np.ndarray]:
    """Zone indices consistent with the European training tables.

    * power zone (LV buses): hop distance from the supplying MV/LV
      transformer, normalised per LV network, ``n_power_zones`` bins;
    * MV line zone: hop distance of the from-bus from the primary,
      normalised per feeder;
    * LV line zone: same as the power zone of the from-bus;
    * reliability zone (all distribution buses): hop distance from the
      primary across MV and LV, normalised per feeder, ``n_rel_zones`` bins.
    """
    _ensure_columns(net)
    import pandapower.topology as top_
    g_all = top_.create_nxgraph(net, include_trafos=True)
    g_lines = top_.create_nxgraph(net, include_trafos=False)
    bus = net.bus
    power_norm = pd.Series(0.0, index=bus.index)
    rel_norm = pd.Series(0.0, index=bus.index)

    for area, idx in bus[bus.voltage_level == "lv"].groupby("lv_area").groups.items():
        src = bus.index[(bus.lv_area == area) & (bus.role == "secondary_lv")]
        if len(src) == 0:
            continue
        hop = nx.single_source_shortest_path_length(g_lines, int(src[0]))
        h = pd.Series({b: hop.get(b, 0) for b in idx}, dtype=float)
        power_norm.loc[h.index] = h / h.max() if h.max() > 0 else 0.0

    for feeder, idx in bus[bus.feeder.astype(str) != ""].groupby("feeder").groups.items():
        src = bus.index[(bus.feeder == feeder) & (bus.role == "primary")]
        if len(src) == 0:
            continue
        hop = nx.single_source_shortest_path_length(g_all, int(src[0]))
        h = pd.Series({b: hop.get(b, np.nan) for b in idx}, dtype=float)
        h = h.fillna(h.max())
        rel_norm.loc[h.index] = h / h.max() if h.max() > 0 else 0.0

    def binz(s, n):
        return np.clip(np.floor(s.values * n).astype(int), 0, n - 1)

    power_zone = binz(power_norm, n_power_zones)
    rel_zone = binz(rel_norm, n_rel_zones)
    mv_norm = pd.Series(0.0, index=bus.index)
    for feeder, idx in bus[(bus.voltage_level == "mv") & (bus.feeder.astype(str) != "")].groupby("feeder").groups.items():
        src = bus.index[(bus.feeder == feeder) & (bus.role == "primary")]
        if len(src) == 0:
            continue
        hop = nx.single_source_shortest_path_length(g_lines, int(src[0]))
        h = pd.Series({b: hop.get(b, 0) for b in idx}, dtype=float)
        mv_norm.loc[h.index] = h / h.max() if h.max() > 0 else 0.0
    mv_zone_bus = pd.Series(binz(mv_norm, n_power_zones), index=bus.index)
    pz = pd.Series(power_zone, index=bus.index)
    line_zone = np.where(net.line.voltage_level.values == "lv",
                         pz.loc[net.line.from_bus].values, mv_zone_bus.loc[net.line.from_bus].values)
    return dict(power_zone=power_zone, rel_zone=rel_zone, line_zone=line_zone.astype(int),
                power_norm=power_norm.values, rel_norm=rel_norm.values)


def _take(arr: np.ndarray, n: int) -> np.ndarray:
    """First ``n`` samples along axis 0, cycling if fewer are available."""
    if arr.shape[0] >= n:
        return arr[:n]
    reps = int(math.ceil(n / arr.shape[0]))
    return np.concatenate([arr] * reps, axis=0)[:n]


def _aggregate_customers(ph, pw, n_cust, load_mask, g_inf: float = 0.2, group=None):
    """Scale connection-level samples to ``n`` customers per bus.

    The coincidence factor is evaluated on the customer count of the whole
    ``group`` (LV network) a bus belongs to, so the sum over an LV network
    equals the coincident peak used to size its transformer
    (``GridProfile.peak_kw``).  Without ``group`` each bus is its own group.
    """
    n = np.where(load_mask, np.maximum(n_cust, 1), 1).astype(float)
    if group is None:
        n_grp = n
    else:
        g = pd.Series(np.where(load_mask, n, 0.0)).groupby(np.asarray(group)).transform("sum").values
        n_grp = np.where(load_mask, np.maximum(g, 1.0), 1.0)
    scale = n * _coincidence(n_grp, g_inf)
    tot = pw.sum(axis=-1)
    share = np.where(tot[..., None] > 0, pw / np.maximum(tot[..., None], 1e-12), 1.0 / 3.0)
    share = 1.0 / 3.0 + (share - 1.0 / 3.0) / np.sqrt(n)[None, :, None]
    pw2 = share * (tot * scale[None, :])[..., None]
    ph2 = np.where((n[None, :] > 1) & load_mask[None, :], 6, ph)
    return ph2, pw2


def calibrate_reliability_samples(freq: np.ndarray, dur: np.ndarray, target_saifi: Optional[float] = None,
                                  target_caidi: Optional[float] = None, target_saidi: Optional[float] = None,
                                  weights: Optional[np.ndarray] = None, rng=None):
    """Rescale reliability samples to regional targets.

    No open European dataset publishes *per-bus* interruption statistics, so
    the Bayesian reliability models keep their (legacy) spatial structure –
    more and longer interruptions further from the primary – and are
    rescaled so that the customer-weighted mean matches published regional
    indices (e.g. Enedis "critère B" / CEER SAIDI & SAIFI).

    * Frequencies stay integer: binomial thinning when the target is lower,
      Poisson superposition when it is higher.
    * Durations are scaled so that their mean over interrupted buses equals
      ``target_caidi`` (or ``target_saidi / target_saifi``); the output unit
      is the unit of the target (e.g. minutes).
    """
    rng = np.random.default_rng(rng)
    freq = np.asarray(freq, dtype=float)
    dur = np.asarray(dur, dtype=float)
    w = np.ones(freq.shape[-1]) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    if target_caidi is None and target_saidi is not None and target_saifi:
        target_caidi = target_saidi / target_saifi
    if target_saifi is not None:
        cur = float((freq * w).sum(axis=-1).mean())
        if cur > 0:
            f = target_saifi / cur
            counts = np.round(freq).astype(int)
            if f <= 1:
                freq = rng.binomial(counts, f).astype(float)
            else:
                freq = counts + rng.poisson(counts * (f - 1.0))
    if target_caidi is not None:
        pos = dur > 0
        if pos.any():
            dur = dur * (target_caidi / float(dur[pos].mean()))
    return freq, dur


def generate_european_samples(net, n_samples: int = 100, profile: Optional[object] = "EU",
                              power_model=None, mv_impedance_model=None, lv_impedance_model=None,
                              frequency_model=None, duration_model=None,
                              reliability_targets: Optional[Dict[str, float]] = None,
                              include_reliability: bool = True, output_prefix: Optional[str] = None,
                              random_seed: Optional[int] = None, aggregate_customers: bool = True) -> Dict:
    """Sample Bayesian parameters for a European grid.

    * LV buses carry customers (power/phase model, European mode); MV and
      transmission buses are three-phase with no customer load.
    * MV and LV line impedances come from separate European traces.
      Transmission line impedances are deterministic (profile tables).
    * Reliability uses the legacy traces, optionally calibrated with
      ``reliability_targets = dict(saifi=..., saidi=...|caidi=...)``.

    The European power trace is learned *per service connection*
    (SimBench).  An OSM/Enedis LV bus usually represents a street segment
    with ``bus.n_customers`` connections, so with ``aggregate_customers``
    the sampled connection power is multiplied by
    ``n * g(N)`` where ``N`` is the number of customers of the whole LV
    network (Velander-type coincidence factor, ``g(1)=1``, ``g(inf)=0.2``),
    i.e. the LV network peaks at the same coincident demand used to size
    its transformer and its phase unbalance shrinks like ``1/sqrt(n)``
    (buses with several customers become ``ABC``).

    Results are returned as arrays and, if ``output_prefix`` is given, saved
    with the same CSV schema as the original package so that
    :func:`bayesgrid.save_synthetic_network` can consume them.
    """
    from .grid_generator import (BayesianPowerModel, BayesianImpedanceModel, BayesianFrequencyModel,
                                 BayesianDurationModel, save_power_phase_samples,
                                 save_bus_metric_samples, save_impedance_samples)

    prof = get_profile(profile)
    zones = compute_european_zones(net)
    rng = np.random.default_rng(random_seed)
    out: Dict = dict(zones=zones, bus_index=net.bus.index.values, line_index=net.line.index.values)

    pm = power_model or BayesianPowerModel(region=prof.code)
    load_mask = (net.bus.voltage_level == "lv").values
    ph, pw, phase_map = pm.generate_european(zones["power_zone"], load_bus_mask=load_mask,
                                             random_seed=random_seed)
    ph, pw = _take(ph, n_samples), _take(pw, n_samples)
    if aggregate_customers and "n_customers" in net.bus.columns:
        ph, pw = _aggregate_customers(ph, pw, net.bus.n_customers.fillna(1).values, load_mask,
                                      g_inf=prof.coincidence_inf, group=net.bus.lv_area.astype(str).values)
    out["phases"], out["power"] = ph, pw
    out["phase_map"] = phase_map

    n_lines = len(net.line)
    r = np.zeros((n_samples, n_lines))
    x = np.zeros((n_samples, n_lines))
    r[:] = net.line.r_ohm_per_km.values
    x[:] = net.line.x_ohm_per_km.values
    for level, model in (("mv", mv_impedance_model), ("lv", lv_impedance_model)):
        sel = np.where(net.line.voltage_level.values == level)[0]
        if len(sel) == 0:
            continue
        model = model or BayesianImpedanceModel(region=prof.code, level=level)
        gr, gx = model.generate_data(new_elec_dist_idx=zones["line_zone"][sel], random_seed=random_seed)
        r[:, sel] = _take(gr, n_samples)
        x[:, sel] = _take(gx, n_samples)
    out["r"], out["x"] = r, x

    if include_reliability:
        dist_mask = net.bus.voltage_level.isin(["mv", "lv"]).values
        fm = frequency_model or BayesianFrequencyModel()
        dm = duration_model or BayesianDurationModel()
        f = _take(fm.generate_data(new_hop_zone_idx=zones["rel_zone"], random_seed=random_seed), n_samples)
        d = _take(dm.generate_data(new_hop_zone_idx=zones["rel_zone"], random_seed=random_seed), n_samples)
        if reliability_targets:
            f[:, dist_mask], d[:, dist_mask] = calibrate_reliability_samples(
                f[:, dist_mask], d[:, dist_mask], target_saifi=reliability_targets.get("saifi"),
                target_caidi=reliability_targets.get("caidi"), target_saidi=reliability_targets.get("saidi"),
                weights=load_mask[dist_mask].astype(float) + 1e-9, rng=rng)
        f[:, ~dist_mask] = 0
        d[:, ~dist_mask] = 0
        out["frequency"], out["duration"] = f, d

    if output_prefix:
        bidx = pd.Series(net.bus.index.values)
        lidx = pd.Series(net.line.index.values)
        save_power_phase_samples(out["phases"], out["power"], bidx, phase_map, n_samples,
                                 f"{output_prefix}_bus_power_and_phase_SAMPLES.csv")
        save_impedance_samples(r, x, lidx, n_samples, f"{output_prefix}_line_impedance_SAMPLES.csv")
        if include_reliability:
            save_bus_metric_samples(out["frequency"], "CAIFI_FIC", bidx, n_samples,
                                    f"{output_prefix}_bus_frequency_SAMPLES.csv")
            save_bus_metric_samples(out["duration"], "CAIDI_DIC", bidx, n_samples,
                                    f"{output_prefix}_bus_duration_SAMPLES.csv")
    return out


def apply_sample_to_pandapower(net, sample: int, samples: Dict, profile: Optional[object] = "EU",
                               load_model: str = "asymmetric", z0_z1_mv: float = 2.5, z0_z1_lv: float = 3.0):
    """Return a copy of ``net`` with sample ``sample`` applied.

    * customer power (kW per phase) -> ``asymmetric_load`` (or balanced
      ``load``) with the profile power factor;
    * sampled MV/LV positive-sequence R/X -> line parameters, plus zero-
      sequence data (``r0 = z0_z1 * r1``) so ``pp.runpp_3ph`` can be used.
    """
    prof = get_profile(profile)
    import copy
    n2 = copy.deepcopy(net)
    tanphi = math.tan(math.acos(prof.power_factor))
    p = samples["power"][sample] / 1000.0  # kW -> MW
    for i, b in enumerate(samples["bus_index"]):
        pa, pb, pc = p[i]
        if pa + pb + pc <= 0:
            continue
        if load_model == "asymmetric":
            pp.create_asymmetric_load(n2, int(b), p_a_mw=pa, p_b_mw=pb, p_c_mw=pc,
                                      q_a_mvar=pa * tanphi, q_b_mvar=pb * tanphi, q_c_mvar=pc * tanphi,
                                      type="wye")
        else:
            pt = pa + pb + pc
            pp.create_load(n2, int(b), p_mw=pt, q_mvar=pt * tanphi)
    rr, xx = samples["r"][sample], samples["x"][sample]
    lvl = n2.line.voltage_level.values
    dist = np.isin(lvl, ["mv", "lv"])
    n2.line.loc[dist, "r_ohm_per_km"] = rr[dist]
    n2.line.loc[dist, "x_ohm_per_km"] = xx[dist]
    ratio = np.where(lvl == "lv", z0_z1_lv, z0_z1_mv)
    n2.line["r0_ohm_per_km"] = n2.line.r_ohm_per_km * ratio
    n2.line["x0_ohm_per_km"] = n2.line.x_ohm_per_km * ratio
    n2.line["c0_nf_per_km"] = n2.line.c_nf_per_km * 0.6
    if len(n2.trafo) and load_model == "asymmetric":
        # pandapower's runpp_3ph supports only YNyn / Dyn / Yzn transformers.
        bad = ~n2.trafo.vector_group.isin(["YNyn", "Dyn", "Yzn"])
        if bad.any():
            warnings.warn(f"{int(bad.sum())} transformer(s) with vector groups "
                          f"{sorted(set(n2.trafo.vector_group[bad]))} set to 'YNyn' for runpp_3ph.")
            n2.trafo.loc[bad, "vector_group"] = "YNyn"
    if len(n2.trafo):
        for col, val in (("vk0_percent", n2.trafo.vk_percent), ("vkr0_percent", n2.trafo.vkr_percent),
                         ("mag0_percent", 100.0), ("mag0_rx", 0.0), ("si0_hv_partial", 0.9)):
            n2.trafo[col] = val
    return n2
