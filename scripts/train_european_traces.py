#!/usr/bin/env python
"""
Train the European bayesgrid traces on open data.

Data
----
* SimBench complete MV+LV grids (``1-MVLV-{rural,semiurb,urban,comm}-all-0-sw``,
  ~29 000 LV customer buses, ~30 000 LV and ~480 MV cable/line segments) for
  the power/phase model and for separate MV and LV impedance models.
* Optionally your own tables (e.g. built from Enedis data or a DSO export)
  with the same columns, passed with ``--bus-table`` / ``--line-table``.

Outputs (``--out``, default ``src/bayesgrid/traces/eu``)::

    trace_power_and_phase_eu   trace_r_mv_eu   trace_x_mv_eu
    trace_r_lv_eu              trace_x_lv_eu

Per-bus / per-line latent variables that are re-drawn at generation time
(``probs``, ``mu_p``) are dropped and the posterior is stored as float32,
which keeps the traces small enough to ship with the package.

Examples
--------
Quick (CI / laptop, ~10-20 min)::

    python scripts/train_european_traces.py --quick

Production::

    python scripts/train_european_traces.py --n-buses 8000 --n-lv-lines 8000 \
        --draws 1000 --tune 1000 --chains 4 --cores 4
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd


def _slim(trace, drop=("probs", "mu_p")):
    post = trace.posterior
    post = post.drop_vars([v for v in drop if v in post.data_vars])
    # float32 halves the size, but simplex variables (mixture weights,
    # Dirichlet splits) must stay float64 and exactly normalised, otherwise the
    # categorical draw of a mixture component can fall outside [0, K).
    simplex = {"w_by_zone", "split_factor_tri"}
    post = post.astype({v: "float32" for v in post.data_vars
                        if post[v].dtype.kind == "f" and v not in simplex})
    for v in simplex & set(post.data_vars):
        x = post[v].astype("float64")
        post[v] = x / x.sum(dim=x.dims[-1])
    trace.posterior = post
    for g in ("sample_stats", "log_likelihood", "prior", "prior_predictive", "posterior_predictive"):
        if g in trace.groups() and g != "sample_stats":
            delattr(trace, g)
    return trace


def _stratified(df, col, n, seed):
    if n is None or len(df) <= n:
        return df
    frac = n / len(df)
    return df.groupby(col, group_keys=False).apply(lambda g: g.sample(max(1, int(round(len(g) * frac))),
                                                                       random_state=seed))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "src", "bayesgrid", "traces", "eu"))
    ap.add_argument("--bus-table", help="CSV with hop_distance_normalized, phases, P_A, P_B, P_C (kW)")
    ap.add_argument("--line-table", help="CSV with electrical_distance_to_substation, R1, X1, level")
    ap.add_argument("--simbench-codes", nargs="*", default=None)
    ap.add_argument("--phase-profile", default="DE", help="profile whose single-phase limit labels SimBench phases")
    ap.add_argument("--n-buses", type=int, default=3000)
    ap.add_argument("--n-lv-lines", type=int, default=4000)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jitter", type=float, default=0.01,
                    help="relative noise added to R/X (cable catalogues are discrete; avoids a degenerate Gamma fit)")
    ap.add_argument("--only", nargs="*", choices=["power", "mv", "lv"], default=["power", "mv", "lv"])
    ap.add_argument("--quick", action="store_true", help="small, fast run")
    a = ap.parse_args(argv)
    if a.quick:
        a.n_buses, a.n_lv_lines, a.draws, a.tune = 1500, 2000, 300, 300

    from bayesgrid import (BayesianImpedanceModel, BayesianPowerModel, preprocess_impedance_data,
                           preprocess_power_and_phase_data)
    from bayesgrid.trace_io import save_trace

    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    if a.bus_table and a.line_table:
        bus, line = pd.read_csv(a.bus_table), pd.read_csv(a.line_table)
    else:
        from bayesgrid.data.simbench_data import DEFAULT_SIMBENCH_CODES, simbench_training_tables
        bus, line = simbench_training_tables(a.simbench_codes or DEFAULT_SIMBENCH_CODES, profile=a.phase_profile,
                                             seed=a.seed)
    sample_kw = dict(draws=a.draws, tune=a.tune, chains=a.chains, cores=a.cores, random_seed=a.seed,
                     progressbar=False, target_accept=0.9)
    report = dict(args=vars(a), n_bus_rows=len(bus), n_line_rows=len(line))

    if "power" in a.only:
        b = bus.copy()
        b["zone"] = np.clip((b.hop_distance_normalized * 10).astype(int), 0, 9)
        b = _stratified(b, "zone", a.n_buses, a.seed).reset_index(drop=True)
        hz, ph, pw, nz = preprocess_power_and_phase_data(b, n_discrete=10)
        t0 = time.time()
        m = BayesianPowerModel(load_default=False)
        tr = m.learn(hz, ph, pw, n_zones=nz, **sample_kw)
        report["power"] = dict(n=len(b), seconds=round(time.time() - t0, 1),
                               phase_share=b.phases.value_counts(normalize=True).round(4).to_dict(),
                               mean_kw=float(b[["P_A", "P_B", "P_C"]].sum(1).mean()))
        save_trace(_slim(tr), os.path.join(a.out, "trace_power_and_phase_eu.nc"), prefer="netcdf4")

    for level in ("mv", "lv"):
        if level not in a.only:
            continue
        l = line[line.level == level].copy()
        if level == "lv":
            l = _stratified(l.assign(zone=np.clip((l.electrical_distance_to_substation * 10).astype(int), 0, 9)),
                            "zone", a.n_lv_lines, a.seed)
        l = l.reset_index(drop=True)
        if a.jitter > 0:
            l["R1"] = l.R1 * (1 + a.jitter * rng.standard_normal(len(l))).clip(0.5, 1.5)
            l["X1"] = l.X1 * (1 + a.jitter * rng.standard_normal(len(l))).clip(0.5, 1.5)
        ez, r1, x1, nz = preprocess_impedance_data(l, n_discrete=10)
        t0 = time.time()
        m = BayesianImpedanceModel(load_default=False)
        tr_r = m.learn_r(ez, r1, nz, **sample_kw)
        tr_x = m.learn_x(ez, x1, nz, **sample_kw)
        report[level] = dict(n=len(l), seconds=round(time.time() - t0, 1),
                             r1_mean=float(np.mean(r1)), x1_mean=float(np.mean(x1)))
        save_trace(_slim(tr_r), os.path.join(a.out, f"trace_r_{level}_eu.nc"), prefer="netcdf4")
        save_trace(_slim(tr_x), os.path.join(a.out, f"trace_x_{level}_eu.nc"), prefer="netcdf4")

    with open(os.path.join(a.out, "training_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
