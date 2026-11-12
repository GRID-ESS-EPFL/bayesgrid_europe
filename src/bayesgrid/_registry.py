import pooch
import os

# --- 1. Define the base URL to your data ---
# This is the URL to your GitHub release (or other host)
BASE_URL = "https://github.com/HenriqueCaetano1/bayesgrid_data/releases/download/start/"

# --- 2. Define the local cache path ---
# This will be a user-specific cache folder, e.g.:
# C:\Users\YourUser\AppData\Local\bayesgrid\cache
CACHE_PATH = pooch.os_cache("bayesgrid")

#: Traces shipped inside the package (``src/bayesgrid/traces``).
PACKAGED_TRACE_DIR = os.path.join(os.path.dirname(__file__), "traces")

#: Users can point this environment variable at a folder that contains
#: their own traces (same file names as below) to override the defaults.
TRACE_DIR_ENV = "BAYESGRID_TRACE_DIR"

# --- 3. Define the registry of all your files ---
TRACE_FILES = {
    "power": {
        "filename": "trace_power_and_phase.nc",
        "known_hash": "sha256:aca05e41296b11506d20df62efe6b073b8aac40c99f84bca35d1fa507db1ff13",
    },
    "frequency": {
        "filename": "trace_fic.nc",
        "known_hash": "sha256:e6be78cd3d1c587254d56e9b6054673d9a65b82dcc703b2538639b53e8d5b4e0",
    },
    "duration": {
        "filename": "trace_dic.nc",
        "known_hash": "sha256:f533cbc4e45f59db0848fa87b894feab1c8f5d78ead9c8a302241feb1103650d",
    },
    "impedance_r": {
        "filename": "trace_r.nc",
        "known_hash": "sha256:48a26553f88a763dfb3250d86004fd6ebbe153fddf838c1f6bcc4fce8003796c",
    },
    "impedance_x": {
        "filename": "trace_x.nc",
        "known_hash": "sha256:4f36194d361e25ac469b646df4d300fd8a7a5c9af91f7beb21b610243f66f4e1",
    },
}

#: European traces trained on open European data (see
#: ``scripts/train_european_traces.py``).  They are shipped inside the
#: package (``traces/eu``) as portable trace directories or ``.nc`` files.
#: Reliability (frequency/duration) traces have no open European bus-level
#: training data yet; they fall back to the legacy traces and are rescaled
#: with ``bayesgrid.european.calibrate_reliability_samples``.
EU_TRACE_FILES = {
    "power": "eu/trace_power_and_phase_eu",
    "impedance_r_mv": "eu/trace_r_mv_eu",
    "impedance_x_mv": "eu/trace_x_mv_eu",
    "impedance_r_lv": "eu/trace_r_lv_eu",
    "impedance_x_lv": "eu/trace_x_lv_eu",
}


def _candidates(rel):
    """Yield candidate local paths for a relative trace name."""
    roots = []
    if os.environ.get(TRACE_DIR_ENV):
        roots.append(os.environ[TRACE_DIR_ENV])
    roots.append(PACKAGED_TRACE_DIR)
    for root in roots:
        base = os.path.join(root, rel)
        for p in (base, base + ".nc", os.path.join(root, os.path.basename(rel)),
                  os.path.join(root, os.path.basename(rel)) + ".nc"):
            yield p


def fetch_trace(trace_name, region=None):
    """
    Fetches a pre-trained trace file.

    Args:
        trace_name: one of ``TRACE_FILES`` (legacy) or ``EU_TRACE_FILES``.
        region: ``None``/``'BR'`` for the original Brazilian traces, or any
            European profile code (``'EU'``, ``'FR'``, ``'DE'`` ...) to use
            the European traces.  European traces are looked up in
            ``$BAYESGRID_TRACE_DIR`` first and then in the package.

    If a legacy file is not in the local cache, it will be downloaded from
    the repository and saved for future use.
    """
    if region is not None and str(region).upper() not in ("BR", "LEGACY"):
        if trace_name not in EU_TRACE_FILES:
            raise ValueError(
                f"No European trace '{trace_name}'. Available: {sorted(EU_TRACE_FILES)}. "
                "Reliability traces are legacy-only; use region=None and calibrate.")
        for p in _candidates(EU_TRACE_FILES[trace_name]):
            if os.path.exists(p):
                return p
        raise FileNotFoundError(
            f"European trace '{trace_name}' not found. Train it with "
            "scripts/train_european_traces.py or set $BAYESGRID_TRACE_DIR.")

    if trace_name not in TRACE_FILES:
        raise ValueError(f"Unknown trace file: {trace_name}")

    file_info = TRACE_FILES[trace_name]

    # Local override (e.g. offline machines).
    if os.environ.get(TRACE_DIR_ENV):
        local = os.path.join(os.environ[TRACE_DIR_ENV], file_info["filename"])
        if os.path.exists(local):
            return local

    # This is the simplified one-shot function
    # It handles downloading, caching, and hash-checking all in one.
    file_path = pooch.retrieve(
        url=f"{BASE_URL}{file_info['filename']}",
        known_hash=file_info["known_hash"],
        fname=file_info["filename"], # The name to save it as
        path=CACHE_PATH,             # The local directory to cache it
        progressbar=True,
    )

    return file_path
