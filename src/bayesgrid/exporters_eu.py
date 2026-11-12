"""
Exporters for European (50 Hz, 400/230 V four-wire LV, three-phase MV)
synthetic grids.

The legacy exporters in :mod:`bayesgrid.exporters` encode Brazilian
conventions (127/220 V, 13.8 kV, 60 Hz Carson constants, single-phase
MV/LV transformers).  These writers instead:

* set ``DefaultBaseFrequency=50`` / ``basefreq`` in OpenDSS and ``f_hz`` in
  pandapower;
* model MV/LV transformers as three-phase Dyn (Delta-Wye grounded), HV/MV
  as YNd and transmission transformers as YNyn;
* model every MV/LV network branch as three-phase (European backbone);
* connect customers line-to-neutral (230 V) per phase, using the profile
  power factor;
* include transmission lines, station transformers and generators.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import pandapower as pp

from .opendss_helpers import format_matrix_for_dss, sequence_to_phase_matrix
from .regions import get_profile

__all__ = ["samples_from_csv", "write_opendss_eu", "save_european_network"]


def samples_from_csv(net, df_power: pd.DataFrame, df_imp: pd.DataFrame,
                     df_freq: Optional[pd.DataFrame] = None, df_dur: Optional[pd.DataFrame] = None) -> Dict:
    """Rebuild the sample arrays of :func:`generate_european_samples` from
    the CSV files (indexed by ``bus_id`` = pandapower bus index and
    ``line_id`` = pandapower line index)."""
    bidx = net.bus.index.values
    lidx = net.line.index.values
    S = int(df_power.sample_id.max()) + 1
    pw = (df_power.set_index(["sample_id", "bus_id"])[["P_A", "P_B", "P_C"]]
          .reindex(pd.MultiIndex.from_product([range(S), bidx]), fill_value=0.0)
          .values.reshape(S, len(bidx), 3))
    ph = (df_power.set_index(["sample_id", "bus_id"])["phase"]
          .reindex(pd.MultiIndex.from_product([range(S), bidx]), fill_value="ABC")
          .values.reshape(S, len(bidx)))
    imp = df_imp.set_index(["sample_id", "line_id"])[["R1_ohm_per_km", "X1_ohm_per_km"]]
    full = pd.MultiIndex.from_product([range(S), lidx])
    r = imp["R1_ohm_per_km"].reindex(full).values.reshape(S, len(lidx))
    x = imp["X1_ohm_per_km"].reindex(full).values.reshape(S, len(lidx))
    r = np.where(np.isnan(r), net.line.r_ohm_per_km.values[None, :], r)
    x = np.where(np.isnan(x), net.line.x_ohm_per_km.values[None, :], x)
    out = dict(power=pw, phase_labels=ph, r=r, x=x, bus_index=bidx, line_index=lidx)
    for key, df, col in (("frequency", df_freq, "CAIFI_FIC"), ("duration", df_dur, "CAIDI_DIC")):
        if df is not None:
            out[key] = (df.set_index(["sample_id", "bus_id"])[col]
                        .reindex(pd.MultiIndex.from_product([range(S), bidx]), fill_value=0.0)
                        .values.reshape(S, len(bidx)))
    return out


def _bus(i) -> str:
    return f"b{int(i)}"


def write_opendss_eu(net, samples: Dict, sample: int, folder: str, profile: Optional[object] = "EU",
                     z0_z1_mv: float = 2.5, z0_z1_lv: float = 3.0, mvasc3: float = 20000.0,
                     write_buscoords: bool = True) -> str:
    """Write one OpenDSS master file for ``sample``.  Returns its path."""
    prof = get_profile(profile)
    os.makedirs(folder, exist_ok=True)
    f = prof.f_hz
    tanphi = math.tan(math.acos(prof.power_factor))
    cmd = ["clear", f"Set DefaultBaseFrequency={f:g}"]

    egs = list(net.ext_grid.bus.values)
    if not egs:
        raise ValueError("Network has no ext_grid.")
    slack = int(egs[0])
    kv0 = float(net.bus.at[slack, "vn_kv"])
    cmd.append(f"New Circuit.bayesgrid_{prof.code} basekv={kv0:g} bus1={_bus(slack)}.1.2.3 pu=1.0 "
               f"phases=3 basefreq={f:g} MVAsc3={mvasc3:g} MVAsc1={mvasc3:g}")
    for k, b in enumerate(egs[1:], 1):
        cmd.append(f"New Vsource.src{k} bus1={_bus(b)}.1.2.3 basekv={net.bus.at[b, 'vn_kv']:g} pu=1.0 "
                   f"phases=3 basefreq={f:g} MVAsc3={mvasc3:g} MVAsc1={mvasc3:g}")

    # --- lines ------------------------------------------------------------
    cmd.append("\n! ---------------- LINES ----------------")
    r_s, x_s = samples["r"][sample], samples["x"][sample]
    lvl = net.line.voltage_level.values if "voltage_level" in net.line else np.array([""] * len(net.line))
    for k, (li, line) in enumerate(net.line.iterrows()):
        if not line.in_service:
            continue
        r1, x1 = max(float(r_s[k]), 1e-6), max(float(x_s[k]), 1e-6)
        ratio = z0_z1_lv if lvl[k] == "lv" else z0_z1_mv
        Z = sequence_to_phase_matrix(r1, x1, z0_to_z1_ratio=ratio)
        c1 = float(line.c_nf_per_km)
        cmd.append(f"New Linecode.lc{li} nphases=3 units=km rmatrix={format_matrix_for_dss(Z.real)} "
                   f"xmatrix={format_matrix_for_dss(Z.imag)} c1={c1:g} c0={0.6 * c1:g} "
                   f"normamps={1000 * float(line.max_i_ka):g} basefreq={f:g}")
        par = int(line.get("parallel", 1) or 1)
        for p_ in range(par):
            cmd.append(f"New Line.l{li}{'' if par == 1 else '_' + str(p_)} bus1={_bus(line.from_bus)}.1.2.3 "
                       f"bus2={_bus(line.to_bus)}.1.2.3 phases=3 linecode=lc{li} "
                       f"length={float(line.length_km):.6f} units=km")

    # --- transformers -----------------------------------------------------
    cmd.append("\n! ---------------- TRANSFORMERS ----------------")
    for ti, t in net.trafo.iterrows():
        if not t.in_service:
            continue
        kva = float(t.sn_mva) * 1000.0
        vk, vkr = float(t.vk_percent), float(t.vkr_percent)
        xhl = math.sqrt(max(vk ** 2 - vkr ** 2, 1e-6))
        vg = str(t.get("vector_group", "") or "").upper()
        if vg.startswith("DYN"):
            conns, lvn = "[delta wye]", ".1.2.3.0"
        elif vg.startswith("YND"):
            conns, lvn = "[wye delta]", ".1.2.3"
        else:
            conns, lvn = "[wye wye]", ".1.2.3"
        nll = 100.0 * float(t.get("pfe_kw", 0.0) or 0.0) / max(kva, 1e-9)
        par = int(t.get("parallel", 1) or 1)
        cmd.append(f"New Transformer.t{ti} phases=3 windings=2 buses=[{_bus(t.hv_bus)}.1.2.3 {_bus(t.lv_bus)}{lvn}] "
                   f"conns={conns} kvs=[{float(t.vn_hv_kv):g} {float(t.vn_lv_kv):g}] "
                   f"kvas=[{kva * par:g} {kva * par:g}] xhl={xhl:.4f} %loadloss={vkr:.4f} "
                   f"%noloadloss={nll:.4f} %imag={float(t.get('i0_percent', 0.0) or 0.0):.4f}")

    # --- generators -------------------------------------------------------
    for el, tag in (("gen", "Generator"), ("sgen", "Generator")):
        for gi, g in net[el].iterrows():
            kv = float(net.bus.at[g.bus, "vn_kv"])
            cmd.append(f"New {tag}.{el}{gi} bus1={_bus(g.bus)}.1.2.3 phases=3 kv={kv:g} "
                       f"kW={1000 * float(g.p_mw):g} pf=1 model=1")

    # --- loads (customers, line-to-neutral) ------------------------------
    cmd.append("\n! ---------------- LOADS ----------------")
    pw = samples["power"][sample]  # kW per phase
    for k, b in enumerate(samples["bus_index"]):
        vn = float(net.bus.at[b, "vn_kv"])
        kv_ln = vn / math.sqrt(3.0)
        for ph, node in enumerate((".1", ".2", ".3")):
            kw = float(pw[k, ph])
            if kw <= 0:
                continue
            cmd.append(f"New Load.c{b}_{'abc'[ph]} bus1={_bus(b)}{node} phases=1 conn=wye kv={kv_ln:.4f} "
                       f"kW={kw:.4f} kvar={kw * tanphi:.4f} model=1 vminpu=0.85 vmaxpu=1.15")

    bases = sorted({round(float(v), 4) for v in net.bus.vn_kv.unique()}, reverse=True)
    cmd += ["\n! ---------------- SOLUTION ----------------",
            f"Set VoltageBases=[{', '.join(f'{v:g}' for v in bases)}]",
            "CalcVoltageBases"]
    if write_buscoords:
        cmd.append("BusCoords buscoords.csv")
    cmd += ["Set ControlMode=off", "Solve"]

    path = os.path.join(folder, f"master_sample_{sample}.dss")
    with open(path, "w") as fh:
        fh.write("\n".join(cmd))
    if write_buscoords and not os.path.exists(os.path.join(folder, "buscoords.csv")):
        rows = []
        for b, row in net.bus.iterrows():
            try:
                x, y = json.loads(row.geo)["coordinates"]
            except Exception:
                continue
            rows.append(f"{_bus(b)},{x},{y}")
        with open(os.path.join(folder, "buscoords.csv"), "w") as fh:
            fh.write("\n".join(rows))
        net.bus.assign(dss_bus=[_bus(b) for b in net.bus.index])[["dss_bus", "name", "vn_kv"] + [
            c for c in ("voltage_level", "role", "feeder", "lv_area", "osm_node") if c in net.bus]
        ].to_csv(os.path.join(folder, "busmap.csv"))
    return path


def save_european_network(net, samples: Dict, output_dir: str, fmt: str = "pandapower",
                          profile: Optional[object] = "EU", samples_to_write=None, **kw) -> list:
    """Export samples of a European grid to ``'pandapower'`` (JSON) or
    ``'opendss'``.  ``samples`` is the dict from
    :func:`generate_european_samples` or :func:`samples_from_csv`."""
    from .european import apply_sample_to_pandapower

    prof = get_profile(profile)
    os.makedirs(output_dir, exist_ok=True)
    S = samples["power"].shape[0]
    idx = range(S) if samples_to_write is None else samples_to_write
    written = []
    for s in idx:
        if fmt.lower() == "pandapower":
            n2 = apply_sample_to_pandapower(net, s, samples, prof, **kw)
            n2.f_hz = prof.f_hz
            for key, col in (("frequency", "CAIFI_FIC"), ("duration", "CAIDI_DIC")):
                if key in samples:
                    n2.bus[col] = pd.Series(samples[key][s], index=samples["bus_index"])
            path = os.path.join(output_dir, f"net_sample_{s}.json")
            pp.to_json(n2, path)
        elif fmt.lower() == "opendss":
            path = write_opendss_eu(net, samples, s, output_dir, prof, **kw)
        else:
            raise ValueError("fmt must be 'pandapower' or 'opendss'")
        written.append(path)
    return written
