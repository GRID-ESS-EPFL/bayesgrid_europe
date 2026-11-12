"""Plotting helpers for European synthetic grids (geographic layout)."""

from __future__ import annotations

import json
from typing import Optional

import numpy as np

__all__ = ["plot_european_network", "network_summary"]

_STYLE = {
    "ehv": dict(color="#b2182b", lw=2.4, label="EHV (≥200 kV)"),
    "hv": dict(color="#ef8a62", lw=1.8, label="HV (45–200 kV)"),
    "mv": dict(color="#2166ac", lw=1.1, label="MV"),
    "lv": dict(color="#67a9cf", lw=0.5, label="LV 0.4 kV"),
}


def _xy(net):
    xy = {}
    for b, g in net.bus.geo.items():
        try:
            xy[b] = json.loads(g)["coordinates"]
        except Exception:
            pass
    return xy


def plot_european_network(net, ax=None, title: Optional[str] = None, show_trafos: bool = True,
                          voltage: Optional[np.ndarray] = None, legend: bool = True):
    """Draw lines coloured by voltage level, MV/LV substations and primaries.

    If ``voltage`` (per-bus p.u., aligned with ``net.bus.index``) is given,
    LV/MV buses are coloured by voltage instead.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    xy = _xy(net)
    lvl = net.line.voltage_level if "voltage_level" in net.line else None
    handles = []
    for level in ("lv", "mv", "hv", "ehv"):
        sel = net.line[lvl == level] if lvl is not None else net.line.iloc[:0]
        segs = []
        geos = sel.geo if "geo" in sel.columns else [None] * len(sel)
        for f, t, g in zip(sel.from_bus, sel.to_bus, geos):
            path = None
            if isinstance(g, str):
                try:
                    path = json.loads(g)["coordinates"]
                except Exception:
                    path = None
            if path is None and f in xy and t in xy:
                path = [xy[f], xy[t]]
            if path:
                segs.append(path)
        if segs:
            st = _STYLE[level]
            ax.add_collection(LineCollection(segs, colors=st["color"], linewidths=st["lw"], zorder=1))
            handles.append(Line2D([], [], color=st["color"], lw=st["lw"] + 0.5, label=st["label"]))
    if show_trafos and len(net.trafo):
        tv = net.trafo.voltage_level if "voltage_level" in net.trafo else None
        mvlv = net.trafo[tv == "mv/lv"] if tv is not None else net.trafo
        p = np.array([xy[b] for b in mvlv.lv_bus if b in xy])
        if len(p):
            s = 6 + 30 * mvlv.sn_mva.values[: len(p)]
            ax.scatter(p[:, 0], p[:, 1], s=s, c="#1b7837", marker="s", zorder=3)
            handles.append(Line2D([], [], color="#1b7837", marker="s", ls="", label="MV/LV substation"))
        other = net.trafo[tv != "mv/lv"] if tv is not None else net.trafo.iloc[:0]
        p = np.array([xy[b] for b in other.hv_bus if b in xy])
        if len(p):
            ax.scatter(p[:, 0], p[:, 1], s=70, c="k", marker="^", zorder=4)
            handles.append(Line2D([], [], color="k", marker="^", ls="", label="HV/MV & EHV/HV station"))
    if "role" in net.bus:
        prim = [xy[b] for b in net.bus.index[net.bus.role == "primary"] if b in xy]
        if prim:
            p = np.array(prim)
            ax.scatter(p[:, 0], p[:, 1], s=160, c="#762a83", marker="*", zorder=6)
            handles.append(Line2D([], [], color="#762a83", marker="*", ls="", ms=10, label="Primary HV/MV substation"))
    if voltage is not None:
        idx = [b for b in net.bus.index if b in xy]
        p = np.array([xy[b] for b in idx])
        v = np.asarray(voltage)[[net.bus.index.get_loc(b) for b in idx]]
        sc = ax.scatter(p[:, 0], p[:, 1], c=v, s=8, cmap="RdYlGn", vmin=0.92, vmax=1.02, zorder=5)
        plt.colorbar(sc, ax=ax, shrink=0.7, label="|V| (p.u.)")
    ax.autoscale()
    lat = np.mean([c[1] for c in xy.values()]) if xy else 45.0
    ax.set_aspect(1.0 / np.cos(np.radians(lat)))
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=11)
    if legend and handles:
        ax.legend(handles=handles, loc="best", fontsize=7, framealpha=0.85)
    return ax


def network_summary(net) -> dict:
    """Key structural numbers of a European network."""
    b, l, t = net.bus, net.line, net.trafo
    lvl = b.voltage_level if "voltage_level" in b else None
    llv = l.voltage_level if "voltage_level" in l else None
    tv = t.voltage_level if "voltage_level" in t else None
    mvlv = t[tv == "mv/lv"] if tv is not None else t
    out = dict(
        buses=len(b), lv_buses=int((lvl == "lv").sum()) if lvl is not None else None,
        mv_buses=int((lvl == "mv").sum()) if lvl is not None else None,
        hv_ehv_buses=int(lvl.isin(["hv", "ehv"]).sum()) if lvl is not None else None,
        mv_kv=sorted({float(v) for v in b.vn_kv[lvl == "mv"]}) if lvl is not None else None,
        transmission_kv=sorted({float(v) for v in b.vn_kv[lvl.isin(["hv", "ehv"])]}) if lvl is not None else None,
        primaries=int((b.role == "primary").sum()) if "role" in b else None,
        mv_lv_substations=len(mvlv),
        median_mv_lv_kva=float(mvlv.sn_mva.median() * 1000) if len(mvlv) else None,
        mv_km=float(l.length_km[llv == "mv"].sum()) if llv is not None else None,
        lv_km=float(l.length_km[llv == "lv"].sum()) if llv is not None else None,
        hv_ehv_km=float(l.length_km[llv.isin(["hv", "ehv"])].sum()) if llv is not None else None,
        customers=int(b.n_customers.fillna(0).sum()) if "n_customers" in b else None,
        generators=len(net.gen) + len(net.sgen),
    )
    return out
