"""
Regional grid conventions for ``bayesgrid``.

The original ``bayesgrid`` code was written around the conventions of the
Brazilian utility data it was trained on (60 Hz, 13.8 kV primary feeders,
127/220 V secondaries, single-phase MV laterals and North-American
transmission classes 69-500 kV).  European grids are built very differently:

* 50 Hz everywhere (EN 50160).
* LV is a 400/230 V three-phase **four-wire** network (EN 60038/IEC 60038).
  Every LV street cable is three-phase; customers are connected single-phase
  (230 V) or three-phase (400 V) at the service connection.
* MV (10-36 kV, country dependent) is always three-phase, three-wire.  There
  are no single-phase MV laterals and no pole-mounted single-phase MV/LV
  transformers as in North/South America.
* One MV/LV ("secondary", "poste HTA/BT", "Ortsnetzstation") substation
  typically feeds 50-400 customers via LV feeders of a few hundred metres.
* Sub-transmission / transmission classes follow ENTSO-E practice
  (e.g. 63/90/225/400 kV in France, 110/220/380 kV in Germany).

A :class:`GridProfile` captures all of these conventions so the topology
generator, the Bayesian models and the exporters can be parameterised per
region.  ``get_profile("BR")`` reproduces the legacy behaviour exactly, so
existing user code that does not pass a profile is unaffected.

The electrical parameter tables below are **typical engineering values**
(manufacturer data sheets, pandapower / SimBench standard types, utility
technical references).  They are meant as sensible defaults for synthetic
grids, not as the data of any specific asset.  Override them by building
your own profile with :func:`dataclasses.replace` or
:func:`register_profile`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "GridProfile",
    "get_profile",
    "list_profiles",
    "register_profile",
    "register_std_types",
    "snap_voltage",
    "line_params_for_voltage",
    "trafo_params_for_voltages",
    "select_mv_lv_trafo",
    "classify_voltage_kv",
]


# ---------------------------------------------------------------------------
# Generic parameter tables (50 Hz, per circuit, per km)
# ---------------------------------------------------------------------------

#: Overhead line parameters by nominal voltage class (kV) at 50 Hz.
#: r/x in Ohm/km, c in nF/km, max_i in kA (per circuit).
EU_OVERHEAD_LINE_PARAMS: Dict[float, Dict[str, float]] = {
    750: dict(r=0.012, x=0.27, c=13.5, max_i=4.0),
    400: dict(r=0.028, x=0.27, c=13.0, max_i=2.6),   # 4 x 490/65 Al/St bundle
    380: dict(r=0.028, x=0.27, c=13.0, max_i=2.6),
    330: dict(r=0.035, x=0.30, c=12.0, max_i=2.0),
    300: dict(r=0.035, x=0.30, c=12.0, max_i=2.0),
    275: dict(r=0.040, x=0.32, c=11.5, max_i=2.0),
    225: dict(r=0.070, x=0.33, c=11.0, max_i=1.3),   # 2-bundle
    220: dict(r=0.070, x=0.33, c=11.0, max_i=1.3),
    150: dict(r=0.100, x=0.40, c=9.0, max_i=0.80),
    132: dict(r=0.100, x=0.40, c=9.0, max_i=0.80),
    130: dict(r=0.100, x=0.40, c=9.0, max_i=0.80),
    120: dict(r=0.110, x=0.40, c=9.0, max_i=0.70),
    110: dict(r=0.120, x=0.39, c=9.0, max_i=0.65),   # 243-AL1/39-ST1A 110.0
    90:  dict(r=0.150, x=0.40, c=9.0, max_i=0.50),
    70:  dict(r=0.150, x=0.40, c=9.0, max_i=0.50),
    66:  dict(r=0.150, x=0.40, c=9.0, max_i=0.50),
    65:  dict(r=0.150, x=0.40, c=9.0, max_i=0.50),
    63:  dict(r=0.150, x=0.40, c=9.0, max_i=0.50),
    60:  dict(r=0.150, x=0.40, c=9.0, max_i=0.50),
    50:  dict(r=0.200, x=0.38, c=10.0, max_i=0.40),
    45:  dict(r=0.200, x=0.38, c=10.0, max_i=0.40),
    40:  dict(r=0.200, x=0.38, c=10.0, max_i=0.40),
    38:  dict(r=0.200, x=0.38, c=10.0, max_i=0.40),
    36:  dict(r=0.200, x=0.38, c=10.0, max_i=0.40),
    33:  dict(r=0.200, x=0.38, c=10.0, max_i=0.40),
    30:  dict(r=0.200, x=0.38, c=10.0, max_i=0.40),
}

#: Underground HV/EHV cable parameters (XLPE, Cu/Al 630-2500 mm^2).
EU_CABLE_LINE_PARAMS: Dict[float, Dict[str, float]] = {
    400: dict(r=0.010, x=0.20, c=200.0, max_i=1.8),
    380: dict(r=0.010, x=0.20, c=200.0, max_i=1.8),
    225: dict(r=0.020, x=0.18, c=190.0, max_i=1.2),
    220: dict(r=0.020, x=0.18, c=190.0, max_i=1.2),
    150: dict(r=0.040, x=0.15, c=190.0, max_i=0.90),
    132: dict(r=0.040, x=0.15, c=190.0, max_i=0.90),
    110: dict(r=0.040, x=0.12, c=187.0, max_i=0.65),  # SimBench 1x630_RM/50
    90:  dict(r=0.050, x=0.12, c=200.0, max_i=0.60),
    63:  dict(r=0.060, x=0.12, c=220.0, max_i=0.60),
    36:  dict(r=0.120, x=0.11, c=250.0, max_i=0.50),
}

#: Legacy (Brazil / North-American) transmission table used by the original
#: code.  ``x_pu_km`` on a 100 MVA base.
LEGACY_TRANS_LINE_PARAMS = {
    500: {"x_pu_km": 0.000155, "x_r": 17.0},
    345: {"x_pu_km": 0.000360, "x_r": 16.0},
    230: {"x_pu_km": 0.000945, "x_r": 12.5},
    161: {"x_pu_km": 0.001828, "x_r": 10.0},
    138: {"x_pu_km": 0.002471, "x_r": 9.1},
    115: {"x_pu_km": 0.003398, "x_r": 8.3},
    69:  {"x_pu_km": 0.003398, "x_r": 8.3},
}
LEGACY_TRAFO_PARAMS = {
    69: {"mva": 42, "x_r": 20},
    115: {"mva": 53, "x_r": 25},
    138: {"mva": 83, "x_r": 30},
    161: {"mva": 100, "x_r": 32},
    230: {"mva": 203, "x_r": 44},
    345: {"mva": 444, "x_r": 60},
    500: {"mva": 812, "x_r": 70},
}

#: MV/LV distribution transformers (EN 50588-1 class AoAk typical data).
#: kVA -> (vk %, vkr %, pfe kW, i0 %)
EU_MV_LV_TRAFOS: Dict[int, Tuple[float, float, float, float]] = {
    50:   (4.0, 1.90, 0.090, 0.50),
    100:  (4.0, 1.75, 0.145, 0.40),
    160:  (4.0, 1.47, 0.210, 0.35),
    250:  (4.0, 1.30, 0.300, 0.30),
    400:  (4.0, 1.15, 0.430, 0.27),
    630:  (4.0, 1.03, 0.600, 0.25),
    800:  (6.0, 1.05, 0.650, 0.25),
    1000: (6.0, 1.05, 0.770, 0.22),
    1250: (6.0, 1.00, 0.950, 0.20),
}


@dataclass(frozen=True)
class HVTrafoClass:
    """Transformer data for a given (HV class -> LV class) band."""
    hv_min: float
    hv_max: float
    lv_min: float
    lv_max: float
    sn_mva: float
    vk_percent: float
    vkr_percent: float


#: Generic European HV transformer bands, ordered from most to least specific.
EU_HV_TRAFO_CLASSES: Tuple[HVTrafoClass, ...] = (
    # EHV/EHV autotransformers (e.g. 400/225 kV ATR, 380/220 kV)
    HVTrafoClass(330, 800, 200, 330, 600.0, 14.0, 0.25),
    # EHV -> HV (e.g. 380/110 kV, 400/132 kV, 400/150 kV)
    HVTrafoClass(330, 800, 45, 200, 350.0, 22.0, 0.26),
    # 220/225 kV -> HV (e.g. 225/63, 225/90, 220/110 kV)
    HVTrafoClass(200, 330, 45, 200, 200.0, 13.0, 0.30),
    # 220/225 kV -> MV (e.g. 225/20 kV in dense French cities)
    HVTrafoClass(200, 330, 0.0, 45, 70.0, 14.0, 0.30),
    # HV -> MV primary substations (63/20, 90/20, 110/20, 132/11 kV)
    HVTrafoClass(45, 200, 0.0, 45, 40.0, 16.0, 0.34),
    # Sub-transmission MV -> MV (33/11, 36/10, 30/10 kV)
    HVTrafoClass(25, 45, 0.0, 25, 16.0, 10.0, 0.60),
    # Generator step-up (catch all, HV side >= 45)
    HVTrafoClass(45, 800, 0.0, 45, 250.0, 14.0, 0.25),
)


# ---------------------------------------------------------------------------
# Standard types that are not shipped with pandapower
# ---------------------------------------------------------------------------

#: Typical French (Enedis) cables & overhead conductors.  Values per km at
#: 50 Hz (c in nF/km, max_i_ka continuous rating).  'type': 'cs' = cable,
#: 'ol' = overhead line (pandapower convention).
FR_STD_LINE_TYPES = {
    # HTA (20 kV)
    "HTA_Al_3x240_souterrain": dict(r_ohm_per_km=0.125, x_ohm_per_km=0.100, c_nf_per_km=340.0, max_i_ka=0.42, type="cs", q_mm2=240, alpha=4.03e-3),
    "HTA_Al_3x150_souterrain": dict(r_ohm_per_km=0.206, x_ohm_per_km=0.110, c_nf_per_km=280.0, max_i_ka=0.32, type="cs", q_mm2=150, alpha=4.03e-3),
    "HTA_Almelec_148_aerien":  dict(r_ohm_per_km=0.224, x_ohm_per_km=0.350, c_nf_per_km=10.0, max_i_ka=0.40, type="ol", q_mm2=148, alpha=4.03e-3),
    "HTA_Almelec_54_aerien":   dict(r_ohm_per_km=0.600, x_ohm_per_km=0.370, c_nf_per_km=9.5, max_i_ka=0.20, type="ol", q_mm2=55, alpha=4.03e-3),
    # BT (400/230 V)
    "BT_Al_3x240+95_souterrain": dict(r_ohm_per_km=0.125, x_ohm_per_km=0.080, c_nf_per_km=600.0, max_i_ka=0.36, type="cs", q_mm2=240, alpha=4.03e-3),
    "BT_Al_3x150+95_souterrain": dict(r_ohm_per_km=0.206, x_ohm_per_km=0.080, c_nf_per_km=550.0, max_i_ka=0.28, type="cs", q_mm2=150, alpha=4.03e-3),
    "BT_Torsade_3x150+70_aerien": dict(r_ohm_per_km=0.206, x_ohm_per_km=0.090, c_nf_per_km=0.0, max_i_ka=0.30, type="ol", q_mm2=150, alpha=4.03e-3),
    "BT_Torsade_3x70+54.6_aerien": dict(r_ohm_per_km=0.443, x_ohm_per_km=0.095, c_nf_per_km=0.0, max_i_ka=0.19, type="ol", q_mm2=70, alpha=4.03e-3),
}

#: Generic UK types (11 kV / LV Waveform cables) – typical values.
UK_STD_LINE_TYPES = {
    "11kV_Al_3c_185_XLPE": dict(r_ohm_per_km=0.164, x_ohm_per_km=0.090, c_nf_per_km=380.0, max_i_ka=0.36, type="cs", q_mm2=185, alpha=4.03e-3),
    "11kV_ACSR_100_OHL":   dict(r_ohm_per_km=0.275, x_ohm_per_km=0.370, c_nf_per_km=9.0, max_i_ka=0.30, type="ol", q_mm2=100, alpha=4.03e-3),
    "LV_Waveform_4c_185":  dict(r_ohm_per_km=0.164, x_ohm_per_km=0.074, c_nf_per_km=600.0, max_i_ka=0.33, type="cs", q_mm2=185, alpha=4.03e-3),
    "LV_ABC_4x95_OHL":     dict(r_ohm_per_km=0.320, x_ohm_per_km=0.090, c_nf_per_km=0.0, max_i_ka=0.24, type="ol", q_mm2=95, alpha=4.03e-3),
}


# ---------------------------------------------------------------------------
# GridProfile
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GridProfile:
    """All regional conventions needed to synthesise a grid.

    Attributes are deliberately explicit so that a reviewer can check every
    convention in one place.
    """

    code: str
    name: str
    f_hz: float = 50.0

    # --- Voltage levels -------------------------------------------------
    #: LV level stored in ``net.bus.vn_kv`` (line-to-line for Europe).
    lv_kv: float = 0.4
    #: LV line-to-neutral voltage, used for single-phase loads.
    lv_ln_kv: float = 0.23
    #: True if ``lv_kv`` is a line-to-neutral value (legacy BR convention).
    lv_kv_is_ln: bool = False
    #: Default primary distribution (MV) voltage.
    mv_kv: float = 20.0
    #: MV levels that are legitimate in this region (used to interpret OSM
    #: ``voltage=*`` tags of primary substations).
    mv_kv_options: Tuple[float, ...] = (10.0, 15.0, 20.0)
    #: Sub-transmission (HV) levels that feed HV/MV primary substations.
    hv_kv_options: Tuple[float, ...] = (110.0,)
    #: Transmission (EHV) levels.
    ehv_kv_options: Tuple[float, ...] = (220.0, 380.0)
    #: Default voltage for an untagged transmission line in OSM.
    default_transmission_kv: float = 110.0
    #: Generator terminal voltage used for step-up transformers.
    gen_terminal_kv: float = 21.0

    # --- Topology conventions -------------------------------------------
    #: ``'radius'`` – European MV/LV secondary-substation placement
    #: (LV networks limited by feeder radius); ``'leaf'`` – legacy rule
    #: (degree-1 chains become LV).
    secondary_substation_method: str = "radius"
    lv_radius_urban_m: float = 250.0
    lv_radius_rural_m: float = 500.0
    #: Median OSM edge length (m) below which an area is considered urban.
    urban_median_edge_m: float = 90.0
    #: Customer density per km of LV street cable (for trafo sizing only).
    #: Defaults from SimBench LV grids (median ~55-58 connections per km).
    customers_per_km_urban: float = 60.0
    customers_per_km_rural: float = 40.0
    #: Peak demand of one service connection (kW).  SimBench LV connections
    #: average ~4.2 kW.  Aggregated with :attr:`coincidence_inf`.
    connection_peak_kw: float = 5.0
    #: Velander-type coincidence factor g(n) = g_inf + (1 - g_inf)/sqrt(n).
    coincidence_inf: float = 0.2
    #: When OSM has no usable primary substation, one synthetic HV/MV primary
    #: is placed per this many km of streets (k-means on the street graph).
    street_km_per_primary: float = 60.0
    #: Target max loading when sizing MV/LV transformers.
    trafo_target_loading: float = 0.8
    mv_lv_trafo_sizes_kva: Tuple[int, ...] = (100, 160, 250, 400, 630, 1000)

    # --- Line types -----------------------------------------------------
    line_std_types: Dict[str, str] = field(default_factory=lambda: {
        "mv_urban": "NA2XS2Y 1x240 RM/25 12/20 kV",
        "mv_rural": "94-AL1/15-ST1A 20.0",
        "lv_urban": "NAYY 4x150 SE",
        "lv_rural": "NAYY 4x150 SE",
    })
    custom_std_line_types: Dict[str, Dict[str, float]] = field(default_factory=dict)
    overhead_line_params: Dict[float, Dict[str, float]] = field(default_factory=lambda: dict(EU_OVERHEAD_LINE_PARAMS))
    cable_line_params: Dict[float, Dict[str, float]] = field(default_factory=lambda: dict(EU_CABLE_LINE_PARAMS))
    hv_trafo_classes: Tuple[HVTrafoClass, ...] = EU_HV_TRAFO_CLASSES

    # --- Customers / phases ---------------------------------------------
    #: Phase allocation mode for the Bayesian power model:
    #: ``'european'`` – MV and LV backbone are always ABC, customers are
    #: 1-ph (A/B/C) or 3-ph; ``'graph_consistent'`` – legacy scan model with
    #: single- and two-phase laterals.
    phase_mode: str = "european"
    #: Largest single-phase service connection (kVA).  Used to label
    #: training data (connections above this are three-phase).
    single_phase_max_kva: float = 12.0
    #: Power factor used when Q is not modelled explicitly.
    power_factor: float = 0.95
    #: Unit in which the Bayesian power model's samples are expressed.
    power_unit: str = "kW"

    # --- Bayesian traces ------------------------------------------------
    #: Registry key prefix used to fetch pre-trained traces.
    trace_set: str = "eu"

    # ------------------------------------------------------------------
    @property
    def all_transmission_kv(self) -> Tuple[float, ...]:
        return tuple(sorted(set(self.hv_kv_options) | set(self.ehv_kv_options)))

    @property
    def all_kv(self) -> Tuple[float, ...]:
        return tuple(sorted(set(self.mv_kv_options) | set(self.all_transmission_kv)))

    @property
    def lv_kv_ll(self) -> float:
        """LV line-to-line voltage (kV)."""
        return self.lv_kv * np.sqrt(3) if self.lv_kv_is_ln else self.lv_kv

    @property
    def is_legacy(self) -> bool:
        return self.code == "BR"

    def to_ll(self, v_kv: float) -> float:
        """Return a line-to-line voltage for an arbitrary stored bus voltage."""
        if self.lv_kv_is_ln and np.isclose(v_kv, self.lv_kv):
            return round(self.lv_kv * np.sqrt(3), 4)
        return float(v_kv)

    def peak_kw(self, n_customers: float) -> float:
        """Coincident peak demand (kW) of ``n_customers`` connections."""
        n = max(float(n_customers), 1.0)
        return n * self.connection_peak_kw * (self.coincidence_inf + (1 - self.coincidence_inf) / np.sqrt(n))

    def with_overrides(self, **kwargs) -> "GridProfile":
        """Return a copy of the profile with some attributes replaced."""
        return replace(self, **kwargs)


# ---------------------------------------------------------------------------
# Profile catalogue
# ---------------------------------------------------------------------------

_PROFILES: Dict[str, GridProfile] = {}


def register_profile(profile: GridProfile, overwrite: bool = False) -> GridProfile:
    """Add a profile to the catalogue (key = ``profile.code``)."""
    key = profile.code.upper()
    if key in _PROFILES and not overwrite:
        raise ValueError(f"Profile '{key}' already registered. Use overwrite=True.")
    _PROFILES[key] = profile
    return profile


def list_profiles() -> List[str]:
    return sorted(_PROFILES)


def get_profile(profile: Optional[object] = None) -> GridProfile:
    """Resolve ``profile`` (``None``, a code such as ``'FR'`` or a
    :class:`GridProfile`) to a :class:`GridProfile`.

    ``None`` returns the legacy Brazilian profile so that the original API
    behaves exactly as before.
    """
    if profile is None:
        return _PROFILES["BR"]
    if isinstance(profile, GridProfile):
        return profile
    key = str(profile).upper()
    aliases = {"GB": "UK", "EUROPE": "EU", "BRAZIL": "BR", "LEGACY": "BR", "FRANCE": "FR", "GERMANY": "DE"}
    key = aliases.get(key, key)
    if key not in _PROFILES:
        raise KeyError(f"Unknown grid profile '{profile}'. Available: {list_profiles()}")
    return _PROFILES[key]


def _eu(code, name, mv, mv_opts, hv_opts, ehv_opts, **kw) -> GridProfile:
    return GridProfile(
        code=code, name=name, mv_kv=mv,
        mv_kv_options=tuple(mv_opts), hv_kv_options=tuple(hv_opts),
        ehv_kv_options=tuple(ehv_opts),
        default_transmission_kv=kw.pop("default_transmission_kv", hv_opts[-1] if hv_opts else ehv_opts[0]),
        **kw,
    )


# Legacy profile: reproduces the original hard-coded constants.
register_profile(GridProfile(
    code="BR", name="Legacy (Brazil / Americas, original bayesgrid)",
    f_hz=60.0, lv_kv=0.127, lv_ln_kv=0.127, lv_kv_is_ln=True,
    mv_kv=13.8, mv_kv_options=(13.8,),
    hv_kv_options=(69.0, 115.0, 138.0, 161.0), ehv_kv_options=(230.0, 345.0, 500.0),
    default_transmission_kv=138.0, gen_terminal_kv=13.8,
    secondary_substation_method="leaf",
    mv_lv_trafo_sizes_kva=(630,),
    line_std_types={"mv_urban": "NAYY 4x150 SE", "mv_rural": "NAYY 4x150 SE",
                    "lv_urban": "NAYY 4x50 SE", "lv_rural": "NAYY 4x50 SE"},
    phase_mode="graph_consistent", single_phase_max_kva=np.inf,
    power_factor=0.95, power_unit="W", trace_set="br",
))

# Generic continental-European profile.
register_profile(_eu("EU", "Generic continental Europe (ENTSO-E)", 20.0,
                     (10, 15, 20, 30), (63, 90, 110, 132, 150), (220, 225, 380, 400)))

# France: Enedis HTA 20 kV, BT 400/230 V; RTE 63/90 kV (HTB1), 225/400 kV.
register_profile(_eu(
    "FR", "France (Enedis / RTE)", 20.0, (15, 20, 33), (63, 90), (225, 400),
    default_transmission_kv=63.0,
    line_std_types={
        "mv_urban": "HTA_Al_3x240_souterrain", "mv_rural": "HTA_Almelec_148_aerien",
        "lv_urban": "BT_Al_3x240+95_souterrain", "lv_rural": "BT_Torsade_3x70+54.6_aerien",
    },
    custom_std_line_types=FR_STD_LINE_TYPES,
    lv_radius_rural_m=600.0, customers_per_km_rural=12.0,
    mv_lv_trafo_sizes_kva=(50, 100, 160, 250, 400, 630, 1000),
    single_phase_max_kva=12.0, trace_set="fr",
))

# Germany: VDE-AR-N 4100 limits single-phase connections to 4.6 kVA unbalance.
register_profile(_eu(
    "DE", "Germany", 20.0, (10, 20, 30), (110,), (220, 380),
    single_phase_max_kva=4.6, lv_radius_urban_m=300.0, lv_radius_rural_m=500.0,
    mv_lv_trafo_sizes_kva=(100, 160, 250, 400, 630, 800, 1000),
))

register_profile(_eu("IT", "Italy", 15.0, (15, 20), (132, 150), (220, 380), single_phase_max_kva=10.0))
register_profile(_eu("ES", "Spain", 20.0, (13.2, 15, 20, 25, 30), (45, 66, 132), (220, 400), single_phase_max_kva=14.5))
register_profile(_eu("PT", "Portugal", 15.0, (10, 15, 30), (60,), (150, 220, 400), single_phase_max_kva=10.35))
register_profile(_eu("NL", "Netherlands", 10.0, (10, 20), (50, 110, 150), (220, 380), single_phase_max_kva=5.75))
register_profile(_eu("BE", "Belgium", 11.0, (6.6, 10, 11, 12, 15), (36, 70, 150), (220, 380), default_transmission_kv=70.0))
register_profile(_eu("LU", "Luxembourg", 20.0, (20,), (65,), (220,), default_transmission_kv=65.0))
register_profile(_eu("CH", "Switzerland", 16.0, (11, 16, 20), (50, 110), (220, 380)))
register_profile(_eu("AT", "Austria", 20.0, (10, 20, 30), (110,), (220, 380)))
register_profile(_eu("PL", "Poland", 15.0, (15, 20), (110,), (220, 400)))
register_profile(_eu("CZ", "Czech Republic", 22.0, (22, 35), (110,), (220, 400)))
register_profile(_eu("SK", "Slovakia", 22.0, (22,), (110,), (220, 400)))
register_profile(_eu("HU", "Hungary", 22.0, (11, 22, 35), (120, 132), (220, 400, 750)))
register_profile(_eu("RO", "Romania", 20.0, (10, 20), (110,), (220, 400)))
register_profile(_eu("BG", "Bulgaria", 20.0, (10, 20), (110,), (220, 400)))
register_profile(_eu("GR", "Greece", 20.0, (15, 20), (150,), (400,), default_transmission_kv=150.0))
register_profile(_eu("HR", "Croatia", 20.0, (10, 20), (110,), (220, 400)))
register_profile(_eu("SI", "Slovenia", 20.0, (10, 20), (110,), (220, 400)))
register_profile(_eu("DK", "Denmark", 10.0, (10, 20), (50, 60, 132, 150), (220, 400)))
register_profile(_eu("SE", "Sweden", 10.0, (10, 20), (40, 70, 130), (220, 400), default_transmission_kv=130.0))
register_profile(_eu("NO", "Norway", 22.0, (11, 22), (66, 132), (300, 420), default_transmission_kv=132.0))
register_profile(_eu("FI", "Finland", 20.0, (20,), (110,), (220, 400)))
register_profile(_eu("EE", "Estonia", 10.0, (6, 10, 20, 35), (110,), (330,)))
register_profile(_eu("LV", "Latvia", 20.0, (6, 10, 20), (110,), (330,)))
register_profile(_eu("LT", "Lithuania", 10.0, (6, 10, 35), (110,), (330,)))
register_profile(_eu("IE", "Ireland", 10.0, (10, 20, 38), (110,), (220, 400), single_phase_max_kva=18.0))
register_profile(_eu(
    "UK", "Great Britain", 11.0, (6.6, 11, 33), (33, 66, 132), (275, 400),
    default_transmission_kv=132.0,
    line_std_types={"mv_urban": "11kV_Al_3c_185_XLPE", "mv_rural": "11kV_ACSR_100_OHL",
                    "lv_urban": "LV_Waveform_4c_185", "lv_rural": "LV_ABC_4x95_OHL"},
    custom_std_line_types=UK_STD_LINE_TYPES,
    # Most GB domestic customers are single-phase (up to 100 A fuse).
    single_phase_max_kva=23.0, lv_radius_urban_m=300.0, lv_radius_rural_m=700.0,
    mv_lv_trafo_sizes_kva=(25, 50, 100, 200, 315, 500, 800, 1000),
))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def register_std_types(net, profile: Optional[object] = None) -> None:
    """Register the profile's custom line std types in a pandapower net."""
    import pandapower as pp

    prof = get_profile(profile)
    for name, data in prof.custom_std_line_types.items():
        if not pp.std_type_exists(net, name, element="line"):
            pp.create_std_type(net, dict(data), name=name, element="line")


def snap_voltage(v_kv: Optional[float], options: Sequence[float], default: Optional[float] = None,
                 rel_tol: float = 0.25) -> Optional[float]:
    """Snap a raw voltage (kV) to the nearest value in ``options``.

    Returns ``default`` if ``v_kv`` is missing or no option lies within
    ``rel_tol`` (relative) of it.
    """
    if v_kv is None or (isinstance(v_kv, float) and np.isnan(v_kv)) or not options:
        return default
    opts = np.asarray(sorted(options), dtype=float)
    idx = int(np.argmin(np.abs(opts - v_kv)))
    if abs(opts[idx] - v_kv) <= rel_tol * max(v_kv, 1e-9):
        return float(opts[idx])
    return default


def classify_voltage_kv(v_kv: float, profile: Optional[object] = None) -> str:
    """Return 'lv', 'mv', 'hv' or 'ehv' for a nominal voltage in kV."""
    prof = get_profile(profile)
    if v_kv < 1.0:
        return "lv"
    if v_kv <= max(36.0, max(prof.mv_kv_options)) and v_kv not in prof.hv_kv_options:
        return "mv"
    if prof.ehv_kv_options and v_kv >= min(prof.ehv_kv_options) * 0.9:
        return "ehv"
    return "hv"


def _nearest_key(table: Dict[float, dict], v_kv: float) -> float:
    keys = np.array(sorted(table), dtype=float)
    return float(keys[int(np.argmin(np.abs(keys - v_kv)))])


def line_params_for_voltage(v_kv: float, profile: Optional[object] = None, cable: bool = False,
                            circuits: int = 1) -> Dict[str, float]:
    """Return ``dict(r_ohm_per_km, x_ohm_per_km, c_nf_per_km, max_i_ka)``.

    For the legacy profile the original per-unit table is used (identical to
    ``multi_feeder_grid_generator.calculate_line_params``) with the original
    capacitance/current defaults.
    """
    prof = get_profile(profile)
    if prof.is_legacy:
        std = np.array(sorted(LEGACY_TRANS_LINE_PARAMS))
        key = int(std[int(np.argmin(np.abs(std - v_kv)))])
        p = LEGACY_TRANS_LINE_PARAMS[key]
        z_base = (v_kv ** 2) / 100.0
        x = p["x_pu_km"] * z_base
        return dict(r_ohm_per_km=x / p["x_r"], x_ohm_per_km=x, c_nf_per_km=10.0, max_i_ka=2.0)

    table = prof.cable_line_params if cable and prof.cable_line_params else prof.overhead_line_params
    p = table[_nearest_key(table, v_kv)]
    n = max(int(circuits or 1), 1)
    # Parallel identical circuits -> equivalent single branch.
    return dict(r_ohm_per_km=p["r"] / n, x_ohm_per_km=p["x"] / n,
                c_nf_per_km=p["c"] * n, max_i_ka=p["max_i"] * n)


def trafo_params_for_voltages(vn_hv_kv: float, vn_lv_kv: float, profile: Optional[object] = None) -> Dict[str, float]:
    """Return ``dict(sn_mva, vk_percent, vkr_percent, pfe_kw, i0_percent)``
    for a power transformer between two voltage classes."""
    prof = get_profile(profile)
    if prof.is_legacy:
        std = np.array(sorted(LEGACY_TRAFO_PARAMS))
        key = int(std[int(np.argmin(np.abs(std - vn_hv_kv)))])
        p = LEGACY_TRAFO_PARAMS[key]
        vk = 12.0
        return dict(sn_mva=float(p["mva"]), vk_percent=vk,
                    vkr_percent=vk / np.sqrt(1 + p["x_r"] ** 2), pfe_kw=0.0, i0_percent=0.0)

    for c in prof.hv_trafo_classes:
        if c.hv_min <= vn_hv_kv <= c.hv_max and c.lv_min <= vn_lv_kv < c.lv_max:
            return dict(sn_mva=c.sn_mva, vk_percent=c.vk_percent, vkr_percent=c.vkr_percent,
                        pfe_kw=0.0, i0_percent=0.0)
    # Fallback: scale with HV voltage.
    return dict(sn_mva=max(20.0, vn_hv_kv), vk_percent=12.0, vkr_percent=0.4, pfe_kw=0.0, i0_percent=0.0)


def select_mv_lv_trafo(peak_kva: float, profile: Optional[object] = None) -> Dict[str, float]:
    """Pick the smallest standard MV/LV transformer that keeps loading below
    ``profile.trafo_target_loading``.  Returns pandapower parameters."""
    prof = get_profile(profile)
    sizes = sorted(prof.mv_lv_trafo_sizes_kva)
    target = max(peak_kva, 1.0) / prof.trafo_target_loading
    chosen = next((s for s in sizes if s >= target), sizes[-1])
    table_key = min(EU_MV_LV_TRAFOS, key=lambda k: abs(k - chosen))
    vk, vkr, pfe, i0 = EU_MV_LV_TRAFOS[table_key]
    if prof.is_legacy:
        vk, vkr, pfe, i0 = 4.0, 1.0, 0.5, 0.1
    return dict(sn_mva=chosen / 1000.0, vk_percent=vk, vkr_percent=vkr, pfe_kw=pfe, i0_percent=i0)
