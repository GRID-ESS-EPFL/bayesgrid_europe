"""
Portable reading / writing of ArviZ ``InferenceData`` traces.

The original package stores traces as single NetCDF-4 files (needs
``h5netcdf``/``h5py``).  Some environments (minimal containers, Pyodide,
locked-down workstations) cannot install HDF5.  ``save_trace`` therefore
falls back to a *directory* of NetCDF-3 files (one file per group, written
with SciPy) and ``load_trace`` reads either layout transparently.

Use :func:`convert_trace` to turn a directory trace into a regular NetCDF-4
file once you are in an environment with ``h5netcdf``.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Optional

__all__ = ["load_trace", "save_trace", "convert_trace", "is_trace_dir"]

_META = "bayesgrid_trace.json"


def is_trace_dir(path: str) -> bool:
    return os.path.isdir(path) and os.path.exists(os.path.join(path, _META))


def load_trace(path: str):
    """Load an ``InferenceData`` from a NetCDF-4 file or a trace directory."""
    import arviz as az

    if is_trace_dir(path):
        import xarray as xr

        with open(os.path.join(path, _META)) as f:
            meta = json.load(f)
        groups = {}
        for g in meta["groups"]:
            fp = os.path.join(path, f"{g}.nc")
            with xr.open_dataset(fp, engine="scipy") as ds:
                groups[g] = ds.load()
        return az.InferenceData(**groups)
    if os.path.isdir(path):
        raise FileNotFoundError(f"'{path}' is a directory but not a bayesgrid trace directory.")
    return az.from_netcdf(path)


def save_trace(trace, path: str, prefer: str = "netcdf4") -> str:
    """Save ``trace``.  Tries NetCDF-4 first (``path`` as a file); if that is
    not possible, writes a trace directory at ``path`` (``.nc`` suffix
    stripped).  Returns the path actually written."""
    if prefer == "netcdf4":
        try:
            trace.to_netcdf(path)
            return path
        except Exception as e:  # pragma: no cover - depends on environment
            warnings.warn(f"NetCDF-4 export failed ({type(e).__name__}: {e}); "
                          "writing a portable trace directory instead.")
    out_dir = path[:-3] if path.endswith(".nc") else path
    os.makedirs(out_dir, exist_ok=True)
    groups = list(trace.groups())
    for g in groups:
        ds = getattr(trace, g)
        # NetCDF-3 has no int64 / bool: down-cast safely.
        ds = ds.copy()
        for name in list(ds.variables):
            dt = ds[name].dtype
            if dt.kind == "b":
                ds[name] = ds[name].astype("int8")
            elif dt.kind in "iu" and dt.itemsize > 4:
                ds[name] = ds[name].astype("int32")
        for k, v in list(ds.attrs.items()):
            if not isinstance(v, (str, int, float)):
                ds.attrs[k] = str(v)
        ds.to_netcdf(os.path.join(out_dir, f"{g}.nc"), engine="scipy")
    with open(os.path.join(out_dir, _META), "w") as f:
        json.dump({"format": "bayesgrid-trace-dir/1", "groups": groups}, f)
    return out_dir


def convert_trace(src: str, dst: Optional[str] = None) -> str:
    """Convert a trace directory into a single NetCDF-4 file (needs h5netcdf)."""
    trace = load_trace(src)
    dst = dst or (src.rstrip("/\\") + ".nc")
    trace.to_netcdf(dst)
    return dst
