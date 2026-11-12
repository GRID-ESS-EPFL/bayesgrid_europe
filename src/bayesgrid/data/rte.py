"""
French transmission open data (RTE via ODRE, odre.opendatasoft.com).

RTE publishes, under the Licence Ouverte, the geometry of its overhead and
underground lines with their voltage ("tension": 45/63/90/150/225/400 kV)
and its substations.  :func:`rte_transmission_graph` turns them into the
graph format expected by
:func:`bayesgrid.european.build_transmission_layer`, so a French grid can use
the official RTE topology instead of OSM.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

import networkx as nx

from .enedis import geojson_lines_to_graph
from .opendatasoft import OpendatasoftClient, bbox_where

__all__ = ["RTE_DATASETS", "fetch_rte_layers", "rte_transmission_graph"]

RTE_DATASETS = {
    "lignes_aeriennes": (["lignes-aeriennes-rte-nv", "lignes-aeriennes-rte"], ["lignes aériennes RTE"]),
    "lignes_souterraines": (["lignes-souterraines-rte-nv", "lignes-souterraines-rte"], ["lignes souterraines RTE"]),
    "postes": (["postes-electriques-rte", "postes-electriques-rte-et-client-source"], ["postes électriques RTE"]),
}


def fetch_rte_layers(bbox: Dict[str, float], client: Optional[OpendatasoftClient] = None,
                     geo_field: str = "geo_shape", dataset_ids: Optional[Dict[str, str]] = None) -> Dict[str, Dict]:
    client = client or OpendatasoftClient("odre")
    dataset_ids = dataset_ids or {}
    out = {}
    for layer, (ids, terms) in RTE_DATASETS.items():
        ds = dataset_ids.get(layer) or client.resolve(ids, terms)
        out[layer] = client.export_geojson(ds, where=bbox_where(bbox, geo_field))
        print(f"RTE {layer}: {len(out[layer].get('features', []))} features from '{ds}'")
    return out


def _kv_from_props(props: Dict) -> Optional[float]:
    for k in ("tension", "tension_kv", "voltage", "u_kv"):
        if k in props and props[k] is not None:
            s = str(props[k]).lower()
            if "hors" in s:  # "HORS TENSION" (de-energised)
                return None
            nums = re.findall(r"\d+(?:[.,]\d+)?", s)
            if nums:
                v = float(nums[0].replace(",", "."))
                return v / 1000.0 if v >= 1000 else v
    return None


def rte_transmission_graph(layers: Dict[str, Dict], snap_m: float = 5.0, min_kv: float = 45.0) -> nx.MultiGraph:
    """Convert RTE line layers to a MultiGraph with ``voltage`` (V string,
    OSM-like), ``power`` ('line'/'cable') and ``length`` (m) edge attributes."""
    G = nx.MultiGraph()
    for layer, power in (("lignes_aeriennes", "line"), ("lignes_souterraines", "cable")):
        g = geojson_lines_to_graph([(layers.get(layer, {}), dict(power=power))], snap_m=snap_m)
        for n, d in g.nodes(data=True):
            G.add_node(n, **d)
        for u, v, d in g.edges(data=True):
            kv = _kv_from_props(d.get("props", {}))
            if kv is None or kv < min_kv:
                continue
            G.add_edge(u, v, length=d["length"], power=power, voltage=str(int(round(kv * 1000))))
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    return G
