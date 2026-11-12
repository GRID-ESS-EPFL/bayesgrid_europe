"""Test configuration.

The European tests are designed to run offline.  If optional heavy GIS
dependencies (osmnx / shapely) are missing, light stubs are installed so the
pure-graph parts of the package can still be imported and tested.
"""
import importlib
import os
import sys
import types

import pytest

for _mod in ("osmnx", "shapely"):
    try:
        importlib.import_module(_mod)
    except Exception:  # pragma: no cover - only in minimal environments
        if _mod == "osmnx":
            m = types.ModuleType("osmnx")

            class _S:
                useful_tags_way = []
                useful_tags_node = []
            m.settings = _S()
            sys.modules["osmnx"] = m
        else:
            m = types.ModuleType("shapely")
            g = types.ModuleType("shapely.geometry")
            for name in ("Point", "LineString", "Polygon", "MultiPolygon"):
                setattr(g, name, type(name, (), {}))
            m.geometry = g
            sys.modules["shapely"] = m
            sys.modules["shapely.geometry"] = g


def _has(mod):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


HAS_PYMC = _has("pymc")
HAS_SIMBENCH = _has("simbench")
EU_TRACE_DIR = os.path.join(os.path.dirname(__file__), "..", "src", "bayesgrid", "traces", "eu")
HAS_EU_TRACES = os.path.exists(os.path.join(EU_TRACE_DIR, "trace_power_and_phase_eu")) or \
    os.path.exists(os.path.join(EU_TRACE_DIR, "trace_power_and_phase_eu.nc"))

requires_pymc = pytest.mark.skipif(not HAS_PYMC, reason="pymc not installed")
requires_eu_traces = pytest.mark.skipif(not (HAS_PYMC and HAS_EU_TRACES), reason="European traces not trained")
requires_simbench = pytest.mark.skipif(not HAS_SIMBENCH, reason="simbench not installed")


@pytest.fixture
def street_grid():
    """12 x 12 Manhattan street mesh (70 m blocks) near Paris and its BFS tree."""
    import networkx as nx
    H = nx.Graph()
    for i in range(12):
        for j in range(12):
            H.add_node((i, j), x=2.35 + i * 0.00095, y=48.85 + j * 0.00063)
    for i in range(12):
        for j in range(12):
            if i < 11:
                H.add_edge((i, j), (i + 1, j), length=70.0)
            if j < 11:
                H.add_edge((i, j), (i, j + 1), length=70.0)
    root = (6, 6)
    T = nx.Graph()
    T.add_nodes_from(H.nodes(data=True))
    T.add_edges_from((u, v, {"length": 70.0}) for u, v in nx.bfs_edges(H, root))
    return H, T, root
