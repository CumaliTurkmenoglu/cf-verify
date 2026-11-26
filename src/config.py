"""
Central configuration for the crop-model-verified counterfactual study.
All paths are relative to the project root.
"""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# A pilot run (run_all --pilot sets CFV_PILOT=1) writes to separate folders so it
# can never overwrite the real dataset, results, figures or manuscript numbers.
PILOT_MODE = os.environ.get("CFV_PILOT") == "1"
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / ("processed_pilot" if PILOT_MODE else "processed")
WEATHER_CACHE = DATA_RAW / "weather"
RESULTS = ROOT / ("results_pilot" if PILOT_MODE else "results")
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"
for _p in (DATA_RAW, DATA_PROC, WEATHER_CACHE, RESULTS, TABLES, FIGURES, METRICS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 20260923

# ----------------------------------------------------------------------------
# Crop / simulator
# ----------------------------------------------------------------------------
CROP_NAME = "wheat"
CROP_VARIETY = "Winter_wheat_106"
# WOFOST 8.1, Nitrogen + Water limited production, classic water & N balance
# (pcse.models.Wofost81_NWLP_CWB_CNB, see simulate.py).
# Winter wheat is autumn-sown: sow in autumn of (harvest_year - 1), mature in
# summer of harvest_year. `year` throughout the code denotes the HARVEST year.
TBASE = 0.0  # deg C, GDD base for winter wheat

# ----------------------------------------------------------------------------
# Sites: real winter-wheat-growing locations spanning a climate gradient.
# ----------------------------------------------------------------------------
SITES = [
    # name,            lat,     lon,    region
    ("Wageningen_NL",  51.97,   5.66,  "EU-NW"),
    ("Rothamsted_UK",  51.81,  -0.36,  "EU-NW"),
    ("Toulouse_FR",    43.60,   1.44,  "EU-SW"),
    ("Bologna_IT",     44.49,  11.34,  "EU-S"),
    ("Halle_DE",       51.50,  11.97,  "EU-C"),
    ("Debrecen_HU",    47.53,  21.63,  "EU-C"),
    ("Cordoba_ES",     37.89,  -4.78,  "EU-Med"),
    ("Novi_Sad_RS",    45.25,  19.83,  "EU-SE"),
    ("Krasnodar_RU",   45.04,  38.98,  "EU-E"),
    ("Zhengzhou_CN",   34.75, 113.63,  "Asia-E"),
]

# HARVEST years (weather from the preceding autumn is fetched automatically).
YEARS = list(range(2002, 2021))  # 19 harvest seasons per site

# ----------------------------------------------------------------------------
# Shared soil + initial-condition specification. The SAME field is simulated by
# every crop model (WOFOST = data generator + primary oracle; DSSAT and APSIM =
# independent oracles), so cross-model differences reflect model structure, not
# different soils or starting states.
#   One generic loam profile, 5 layers to the 120 cm rooting depth.
# ----------------------------------------------------------------------------
SOIL = dict(
    thick_cm=[15, 15, 30, 30, 30],
    ll=[0.11, 0.11, 0.12, 0.13, 0.13],      # lower limit / wilting point (m3/m3)
    dul=[0.29, 0.29, 0.30, 0.31, 0.31],     # drained upper limit / field capacity
    sat=[0.44, 0.44, 0.45, 0.46, 0.46],     # saturation
    bd=[1.30, 1.32, 1.35, 1.38, 1.40],      # bulk density (g/cm3)
    oc=[1.0, 0.7, 0.4, 0.3, 0.2],           # organic carbon (%)
    ks_mm_d=[20.0, 20.0, 15.0, 10.0, 10.0], # sat. hydraulic conductivity (APSIM)
)
ROOT_DEPTH_CM = 120.0
INIT_NO3_KGHA = 30.0          # initial mineral N in 0-120 cm (all models)
SIM_START_BEFORE_SOWING_D = 15  # initial conditions are set 15 d before sowing
PLANT_POP_M2 = 250.0          # DSSAT / APSIM plant population (WOFOST: n/a)
IRRIG_EFFICIENCY = 1.0        # applied water reaching the soil (all models)
N_SPLIT = ((150, 0.40), (190, 0.60))   # (days after sowing, fraction of N_total)
IRRIG_DAYS = (190, 215, 240)            # days after sowing; total split equally

# Initial plant-available-water fraction per SITE (deterministic, explicit).
# Derived from each site's antecedent (1 Aug - 30 Sep) climate in the study
# seasons:  f = 0.35 + 0.65 * min(1, mean P/PET), with the same Hargreaves-type
# PET proxy as the aridity feature (see derive_init_paw_frac in simulate.py,
# which reproduces these values). Replaces the previous per-process value from
# Python's salted hash(), which changed between runs -- a reproducibility bug.
INIT_PAW_FRAC = {
    "Wageningen_NL": 1.00, "Rothamsted_UK": 1.00, "Toulouse_FR": 0.80,
    "Bologna_IT": 0.78, "Halle_DE": 1.00, "Debrecen_HU": 0.87,
    "Cordoba_ES": 0.45, "Novi_Sad_RS": 0.86, "Krasnodar_RU": 0.74,
    "Zhengzhou_CN": 1.00,
}


def soil_layer_mid_depths_cm():
    out, top = [], 0.0
    for t in SOIL["thick_cm"]:
        out.append(top + t / 2.0); top += t
    return out


def soil_weighted(key):
    """Thickness-weighted profile mean (used for WOFOST's single-layer soil)."""
    th = SOIL["thick_cm"]
    return sum(v * t for v, t in zip(SOIL[key], th)) / sum(th)


def paw_total_cm():
    """Plant-available water capacity of the rooted profile (cm)."""
    return sum((d - l) * t for d, l, t in zip(SOIL["dul"], SOIL["ll"], SOIL["thick_cm"]))


def init_sw_layers(site_name):
    """Initial volumetric soil water per layer = LL + f * (DUL - LL)."""
    f = INIT_PAW_FRAC[site_name]
    return [l + f * (d - l) for l, d in zip(SOIL["ll"], SOIL["dul"])]


def init_no3_ppm():
    """Uniform NO3-N concentration (mg/kg) giving INIT_NO3_KGHA over the profile."""
    mass = sum(b * t * 0.1 for b, t in zip(SOIL["bd"], SOIL["thick_cm"]))  # kg/ha per ppm
    return INIT_NO3_KGHA / mass

# ----------------------------------------------------------------------------
# Actionable management levers (the ONLY variables a counterfactual may edit).
# name: (low, high, integer?, unit, price_per_unit)
#   sowing_doy : day-of-year of sowing
#   n_total    : total N applied (kg N/ha)  -> split into two dressings
#   irrig_total: total irrigation depth (mm) -> split into events
# Prices are indicative (USD): N ~1.0 $/kg, irrigation ~0.10 $/mm/ha (energy+water)
# ----------------------------------------------------------------------------
# sowing_doy is the autumn sowing day-of-year (Oct 1 = 274 ... Nov 14 = 318).
LEVERS = {
    "sowing_doy":  dict(low=274, high=315, integer=True,  unit="DOY", price=0.0),
    "n_total":     dict(low=0.0, high=280.0, integer=False, unit="kg/ha", price=1.0),
    "irrig_total": dict(low=0.0, high=250.0, integer=False, unit="mm",   price=0.10),
}
LEVER_NAMES = list(LEVERS.keys())

# Agronomic reference for N-surplus (environmental objective):
# N removed by grain per tonne of yield (kg N / t grain). Wheat grain ~ 20 kg N/t.
N_UPTAKE_PER_TON = 20.0

# ----------------------------------------------------------------------------
# Design-of-experiment for the master dataset
# ----------------------------------------------------------------------------
N_LHS_PER_SITEYEAR = 60      # management samples per (site, year)
PILOT = dict(sites=2, years=3, lhs=20)  # for quick validation runs
CO2_PPM = 400.0              # constant atmospheric CO2 in every crop model

# How the training management is sampled.
#  "lhs"      : space-filling Latin Hypercube over the whole lever box (the
#               original design). The surrogate then sees every lever region
#               equally, so there are no thinly sampled regions and the
#               data-manifold (plausibility) argument cannot be tested.
#  "practice" : observational-style data -- most fields follow common practice
#               (truncated normals below), a minority explore the whole box. The
#               surrogate is then well informed near practice and extrapolates
#               towards the extremes, as with real farm records.
MGMT_SAMPLING = "practice"
PRACTICE = dict(
    explore_frac=0.15,                       # share drawn uniformly over the box
    sowing_doy=dict(mean=295.0, sd=8.0),     # ~22 Oct +/- 8 d
    n_total=dict(mean=140.0, sd=45.0),       # kg N/ha
    irrig_zero_prob=0.70,                    # most winter wheat is rainfed
    irrig_total=dict(mean=80.0, sd=50.0),    # mm, when irrigated
)

# Surrogate used to generate recourse for a query in harvest year y:
#  "loyo"     : trained WITHOUT season y (deployment-realistic: the season being
#               advised on is never in the training data).
#  "insample" : one model on all data (the original design; leaks the query
#               season into training and understates the verification gap).
PREDICTOR_MODE = "loyo"
MODEL_THREADS = 8            # fixed thread count -> identical models across runs

# ----------------------------------------------------------------------------
# Counterfactual experiment
# ----------------------------------------------------------------------------
CF_TARGET_QUANTILE = 0.75    # context-conditional yield target
N_QUERY_INSTANCES = 100      # low-yielding instances to seek recourse for
N_SEEDS = 5                  # optimiser seeds for the stochastic-stability check
OPT_SEEDS = [SEED + k for k in range(N_SEEDS)]   # OPT_SEEDS[0] is the primary run
POP_SIZE = 50
N_GEN = 60
ROBUST_SUBSET = 100          # instances used in the climate-robustness study (all queries)
ROBUST_CVAR_ALPHA = 0.2      # worst-20% seasons for CVaR objective
MARGIN_DELTAS = [0.0, 0.01, 0.02, 0.04, 0.06]   # safety-margin sensitivity (E9)
CONFORMAL_ALPHAS = [0.5, 0.3, 0.2, 0.1]          # E11: target reliability 1-alpha
VALID_TOLERANCE = 0.02       # secondary "within 2% of target" validity metric
