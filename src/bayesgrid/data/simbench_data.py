"""
Training tables from the SimBench benchmark grids.

SimBench (https://simbench.de, Meinecke et al., Energies 2020) is an open
data set of German HV/MV/LV benchmark grids with real-world-like topology,
cable types and household/commercial loads, distributed with pandapower.
It is the largest openly available set of *European* distribution grids
with electrical parameters, so it is used here to train the European
power/phase and MV/LV impedance traces.

Output tables follow the column conventions of
``preprocess_power_and_phase_data`` and ``preprocess_impedance_data``:

* bus table: ``hop_distance_normalized``, ``phases``, ``P_A``, ``P_B``,
  ``P_C`` (kW), plus ``grid``, ``level``;
* line table: ``electrical_distance_to_substation`` (normalised hop
  distance of the from-bus), ``R1``, ``X1`` (Ohm/km), ``level`` ('mv'/'lv'),
  ``std_type``, ``length_km``, ``grid``.

SimBench does not publish per-customer phase connections.  Phases are
therefore labelled with a *regulatory rule*: connections up to
``profile.single_phase_max_kva`` (Germany: 4.6 kVA, VDE-AR-N 4100) are
single-phase on a random phase, larger ones three-phase and balanced.
Aggregating several connections on one bus produces realistic multi-phase
and unbalanced bus categories.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from ..regions import get_profile

__all__ = ["DEFAULT_SIMBENCH_CODES", "simbench_training_tables", "simbench_structure_stats"]

#: Complete MV+LV grids (all LV grids attached), today's scenario, with switches.
DEFAULT_SIMBENCH_CODES = (
    "1-MVLV-rural-all-0-sw",
    "1-MVLV-semiurb-all-0-sw",
    "1-MVLV-urban-all-0-sw",
    "1-MVLV-comm-all-0-sw",
)

_LETTERS = np.array(["A", "B", "C"])


def _load_net(code_or_net):
    if isinstance(code_or_net, str):
        import simbench as sb
        return code_or_net, sb.get_simbench_net(code_or_net)
    return getattr(code_or_net, "name", "net"), code_or_net


def _sources(net, lv_max_kv: float = 1.0):
    """Return {'lv': [lv buses of MV/LV trafos], 'mv': [lv buses of HV/MV trafos]}."""
    t = net.trafo[net.trafo.in_service]
    lv_src = t.lv_bus[t.vn_lv_kv < lv_max_kv].tolist()
    mv_src = t.lv_bus[(t.vn_lv_kv >= lv_max_kv) & (t.vn_lv_kv <= 45)].tolist()
    if not mv_src and len(net.ext_grid):
        mv_src = [b for b in net.ext_grid.bus if lv_max_kv <= net.bus.at[b, "vn_kv"] <= 45]
    return {"lv": lv_src, "mv": mv_src}


def _normalised_hops(g: nx.Graph, sources: Iterable[int], buses: Iterable[int]) -> Tuple[pd.Series, pd.Series]:
    """Hop distance from the *own* source, normalised per source component.
    Returns (normalised hop, source id)."""
    buses = set(buses)
    hop, owner = {}, {}
    for s in sources:
        if s not in g:
            continue
        comp = nx.node_connected_component(g, s) & buses | {s}
        d = nx.single_source_shortest_path_length(g.subgraph(comp), s)
        m = max(d.values()) if d else 0
        for b, h in d.items():
            if b not in hop:
                hop[b] = h / m if m > 0 else 0.0
                owner[b] = s
    return pd.Series(hop, dtype=float), pd.Series(owner)


def simbench_training_tables(codes: Iterable = DEFAULT_SIMBENCH_CODES, profile="DE",
                             seed: int = 0, include_unloaded_buses: bool = False):
    """Build (bus_df, line_df) training tables from SimBench grids.

    Args:
        codes: SimBench codes or pandapower nets.
        profile: profile whose ``single_phase_max_kva`` labels the phases.
        seed: RNG seed for the random phase of single-phase connections.
        include_unloaded_buses: keep LV buses without customers.
    """
    import pandapower.topology as top

    prof = get_profile(profile)
    rng = np.random.default_rng(seed)
    bus_tables, line_tables = [], []
    for code in codes:
        name, net = _load_net(code)
        g = top.create_nxgraph(net, include_trafos=False, respect_switches=True)
        src = _sources(net)
        lv_buses = net.bus.index[net.bus.vn_kv < 1.0]
        mv_buses = net.bus.index[(net.bus.vn_kv >= 1.0) & (net.bus.vn_kv <= 45)]
        hop_lv, own_lv = _normalised_hops(g, src["lv"], lv_buses)
        hop_mv, own_mv = _normalised_hops(g, src["mv"], mv_buses)

        # --- customers / phases --------------------------------------------
        loads = net.load[net.load.in_service & net.load.bus.isin(lv_buses)].copy()
        kva = (loads.sn_mva.fillna(np.hypot(loads.p_mw, loads.q_mvar)) * 1000.0).values
        p_kw = loads.p_mw.values * 1000.0
        single = kva <= prof.single_phase_max_kva
        ph = rng.integers(0, 3, size=len(loads))
        pa = np.where(single, np.where(ph == 0, p_kw, 0.0), p_kw / 3)
        pb = np.where(single, np.where(ph == 1, p_kw, 0.0), p_kw / 3)
        pc = np.where(single, np.where(ph == 2, p_kw, 0.0), p_kw / 3)
        per_bus = pd.DataFrame({"bus": loads.bus.values, "P_A": pa, "P_B": pb, "P_C": pc,
                                "n_conn": 1}).groupby("bus").sum()
        idx = lv_buses if include_unloaded_buses else per_bus.index
        bt = per_bus.reindex(idx, fill_value=0.0)
        bt["phases"] = ["".join(_LETTERS[[a > 0, b > 0, c > 0]]) or "ABC"
                        for a, b, c in bt[["P_A", "P_B", "P_C"]].values]
        bt["phases"] = bt["phases"].replace({"AC": "CA"})
        bt["hop_distance_normalized"] = hop_lv.reindex(bt.index).fillna(1.0).values
        bt["source_bus"] = own_lv.reindex(bt.index).values
        bt["grid"] = name
        bt["level"] = "lv"
        bus_tables.append(bt.reset_index().rename(columns={"index": "bus"}))

        # --- lines -----------------------------------------------------------
        ln = net.line[net.line.in_service].copy()
        fb_kv = ln.from_bus.map(net.bus.vn_kv)
        ln["level"] = np.where(fb_kv < 1.0, "lv", np.where(fb_kv <= 45, "mv", "hv"))
        hop_all = pd.concat([hop_lv, hop_mv])
        ln["electrical_distance_to_substation"] = ln.from_bus.map(hop_all)
        ln = ln[ln.level.isin(["mv", "lv"]) & ln.electrical_distance_to_substation.notna()]
        line_tables.append(pd.DataFrame({
            "line": ln.index, "grid": name, "level": ln.level.values,
            "electrical_distance_to_substation": ln.electrical_distance_to_substation.values,
            "R1": ln.r_ohm_per_km.values, "X1": ln.x_ohm_per_km.values,
            "length_km": ln.length_km.values, "std_type": ln.std_type.values}))
    bus_df = pd.concat(bus_tables, ignore_index=True)
    line_df = pd.concat(line_tables, ignore_index=True)
    return bus_df, line_df


def simbench_structure_stats(codes: Iterable = DEFAULT_SIMBENCH_CODES) -> pd.DataFrame:
    """Per-LV-grid structural statistics useful to calibrate a
    :class:`~bayesgrid.regions.GridProfile`: transformer rating, number of
    connections, total cable length and max cable path from the
    transformer (LV radius)."""
    rows = []
    for code in codes:
        name, net = _load_net(code)
        gw = nx.Graph()
        for li, l in net.line[net.line.in_service].iterrows():
            gw.add_edge(l.from_bus, l.to_bus, length=l.length_km * 1000.0)
        t = net.trafo[net.trafo.in_service & (net.trafo.vn_lv_kv < 1.0)]
        loads = net.load.groupby("bus").size()
        for ti, tr in t.iterrows():
            s = tr.lv_bus
            if s not in gw:
                continue
            comp = nx.node_connected_component(gw, s)
            sub = gw.subgraph(comp)
            d = nx.single_source_dijkstra_path_length(sub, s, weight="length")
            rows.append(dict(grid=name, trafo=ti, sn_kva=tr.sn_mva * 1000.0,
                             n_connections=int(loads.reindex(list(comp)).fillna(0).sum()),
                             cable_km=sum(dd["length"] for *_, dd in sub.edges(data=True)) / 1000.0,
                             radius_m=max(d.values()) if d else 0.0))
    df = pd.DataFrame(rows)
    if len(df):
        df["connections_per_km"] = df.n_connections / df.cable_km.replace(0, np.nan)
    return df
