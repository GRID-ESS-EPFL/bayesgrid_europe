"""
Read OpenStreetMap XML extracts (``.osm`` / ``.osm.gz`` / ``.osm.bz2``) without
osmnx, geopandas or an internet connection.

Useful for offline machines, reproducible studies (a dated extract instead of
live Overpass queries) and large regions cut from Geofabrik country files
(``osmium extract -b ... -f osm``).  It produces exactly the objects the
European builders need:

* a drivable street graph (nodes with ``x``/``y``, edges with ``length`` in m),
  simplified like ``osmnx`` (only intersections and dead ends are kept);
* power substations (``power=substation`` and the old ``sub_station`` tag,
  nodes or closed ways) with voltages;
* a power-line graph (``power=line|cable``) with ``voltage``, ``circuits``,
  ``power`` and ``length`` edge attributes;
* power plants / large generators with rated output.
"""

from __future__ import annotations

import bz2
import gzip
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx

__all__ = ["OSMExtract", "read_osm", "DRIVE_HIGHWAYS"]

#: Highway values considered part of the drivable street network (osmnx 'drive').
DRIVE_HIGHWAYS = {
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    "living_street", "road",
}
#: Additional streets that usually carry LV cables (service roads to houses).
SERVICE_HIGHWAYS = {"service"}


def _open(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rb")
    if path.endswith(".bz2"):
        return bz2.open(path, "rb")
    return open(path, "rb")


def _hav(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


class OSMExtract:
    """Parsed OSM extract.  Use :func:`read_osm` to build one."""

    def __init__(self, nodes, ways, node_tags):
        self.nodes: Dict[int, Tuple[float, float]] = nodes          # id -> (lon, lat)
        self.ways: List[Tuple[int, List[int], Dict[str, str]]] = ways
        self.node_tags: Dict[int, Dict[str, str]] = node_tags

    # ------------------------------------------------------------------
    def _in(self, lon, lat, bbox):
        return bbox is None or (bbox["west"] <= lon <= bbox["east"] and bbox["south"] <= lat <= bbox["north"])

    def street_graph(self, bbox: Optional[Dict[str, float]] = None, include_service: bool = False,
                     simplify: bool = True, largest_component: bool = True) -> nx.Graph:
        """Undirected drivable street graph (osmnx-like 'drive' network)."""
        keep = DRIVE_HIGHWAYS | (SERVICE_HIGHWAYS if include_service else set())
        ways = []
        for wid, nds, tags in self.ways:
            if tags.get("highway") in keep and tags.get("area") != "yes":
                nds = [n for n in nds if n in self.nodes and self._in(*self.nodes[n], bbox)]
                if len(nds) >= 2:
                    ways.append(nds)
        use = defaultdict(int)
        for nds in ways:
            for n in nds:
                use[n] += 1
            use[nds[0]] += 1
            use[nds[-1]] += 1
        G = nx.Graph()
        for nds in ways:
            seg_start, acc, pts = nds[0], 0.0, [self.nodes[nds[0]]]
            for a, b in zip(nds[:-1], nds[1:]):
                (lo1, la1), (lo2, la2) = self.nodes[a], self.nodes[b]
                acc += _hav(la1, lo1, la2, lo2)
                pts.append(self.nodes[b])
                if not simplify or use[b] > 1 or b == nds[-1]:
                    if seg_start != b:
                        for n in (seg_start, b):
                            if n not in G:
                                lon, lat = self.nodes[n]
                                G.add_node(n, x=lon, y=lat)
                        if not G.has_edge(seg_start, b) or G[seg_start][b]["length"] > acc:
                            G.add_edge(seg_start, b, length=acc, coords=pts)
                    seg_start, acc, pts = b, 0.0, [self.nodes[b]]
        if largest_component and len(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        return G

    def substations(self, bbox=None) -> List[Dict]:
        """Substations as dicts ``osm_id, coords (lat, lon), voltages (kV), kind, name``."""
        from .european import parse_voltages_kv
        out = []

        def rec(oid, lon, lat, tags):
            if self._in(lon, lat, bbox):
                out.append(dict(osm_id=oid, coords=(lat, lon), voltages=parse_voltages_kv(tags.get("voltage")),
                                kind=str(tags.get("substation", "")).lower(), name=tags.get("name", "")))

        for nid, tags in self.node_tags.items():
            if tags.get("power") in ("substation", "sub_station", "station") and nid in self.nodes:
                rec(nid, *self.nodes[nid], tags)
        for wid, nds, tags in self.ways:
            if tags.get("power") in ("substation", "sub_station", "station"):
                pts = [self.nodes[n] for n in nds if n in self.nodes]
                if pts:
                    rec(wid, sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts), tags)
        return out

    def power_line_graph(self, bbox=None, include_minor: bool = False) -> nx.MultiGraph:
        """``power=line|cable`` ways as a MultiGraph.  Every tower/pole is kept
        as a node (one edge per span), so substations can be connected to the
        nearest point of a line (loop-in) and plots follow the real route."""
        kinds = {"line", "cable"} | ({"minor_line"} if include_minor else set())
        G = nx.MultiGraph()
        for wid, nds, tags in self.ways:
            if tags.get("power") not in kinds:
                continue
            nds = [n for n in nds if n in self.nodes]
            if len(nds) < 2:
                continue
            if bbox is not None and not any(self._in(*self.nodes[n], bbox) for n in nds):
                continue
            for a, b in zip(nds[:-1], nds[1:]):
                for n in (a, b):
                    if n not in G:
                        G.add_node(n, x=self.nodes[n][0], y=self.nodes[n][1])
                L = _hav(self.nodes[a][1], self.nodes[a][0], self.nodes[b][1], self.nodes[b][0])
                G.add_edge(a, b, length=L, power=tags.get("power"), voltage=tags.get("voltage"),
                           circuits=tags.get("circuits"), cables=tags.get("cables"),
                           frequency=tags.get("frequency"), name=tags.get("name"), osmid=wid)
        return G

    def plants(self, bbox=None, min_mw: float = 1.0) -> List[Dict]:
        """``power=plant`` (and ``generator`` with output >= ``min_mw``)."""
        from .european import _parse_power_mw
        out = []

        def add(oid, lon, lat, tags):
            if not self._in(lon, lat, bbox):
                return
            p = _parse_power_mw(tags.get("plant:output:electricity") or tags.get("generator:output:electricity"))
            if tags.get("power") == "generator" and (p is None or p < min_mw):
                return
            if p is not None and p < min_mw:
                return
            src = tags.get("plant:source") or tags.get("generator:source") or "other"
            out.append(dict(id=str(oid), pos=(lat, lon), p_mw=p, source=src))

        for nid, tags in self.node_tags.items():
            if tags.get("power") in ("plant", "generator") and nid in self.nodes:
                add(nid, *self.nodes[nid], tags)
        for wid, nds, tags in self.ways:
            if tags.get("power") in ("plant", "generator"):
                pts = [self.nodes[n] for n in nds if n in self.nodes]
                if pts:
                    add(wid, sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts), tags)
        return out

    def bounds(self) -> Dict[str, float]:
        lons = [p[0] for p in self.nodes.values()]
        lats = [p[1] for p in self.nodes.values()]
        return dict(west=min(lons), east=max(lons), south=min(lats), north=max(lats))


def read_osm(path: str) -> OSMExtract:
    """Stream-parse an OSM XML file (optionally gzip/bz2 compressed)."""
    nodes: Dict[int, Tuple[float, float]] = {}
    node_tags: Dict[int, Dict[str, str]] = {}
    ways = []
    with _open(path) as fh:
        cur_tags, cur_nds = None, None
        for ev, el in ET.iterparse(fh, events=("start", "end")):
            tag = el.tag
            if ev == "start":
                if tag in ("node", "way"):
                    cur_tags, cur_nds = {}, []
                elif tag == "tag" and cur_tags is not None:
                    cur_tags[el.get("k")] = el.get("v")
                elif tag == "nd" and cur_nds is not None:
                    cur_nds.append(int(el.get("ref")))
            else:
                if tag == "node":
                    nid = int(el.get("id"))
                    nodes[nid] = (float(el.get("lon")), float(el.get("lat")))
                    if cur_tags:
                        node_tags[nid] = cur_tags
                    cur_tags = None
                    el.clear()
                elif tag == "way":
                    ways.append((int(el.get("id")), cur_nds, cur_tags))
                    cur_tags, cur_nds = None, None
                    el.clear()
                elif tag == "relation":
                    el.clear()
    return OSMExtract(nodes, ways, node_tags)


def bbox_around(lat: float, lon: float, dist_m: float) -> Dict[str, float]:
    dlat = dist_m / 111_000.0
    dlon = dist_m / (111_000.0 * math.cos(math.radians(lat)))
    return dict(north=lat + dlat, south=lat - dlat, east=lon + dlon, west=lon - dlon)
