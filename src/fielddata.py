"""
Loaders for REAL multi-rate nitrogen experiments, used to check the recourse
findings against measured yields (E14). In such an experiment several nitrogen
rates are observed in the same field and season, so the yield a recommendation
would have given can be read from the measured response curve.

Every loader returns (df, features, info) with one row per plot or treatment:
    unit    : identifier of a field-season (all rows of a unit share everything
              except the nitrogen rate) -- the analogue of a site-season
    group   : the block that is left out together when the predictor is trained
              (the unseen season or the unseen site-year)
    n       : nitrogen applied (kg N/ha)
    y       : measured grain yield (kg/ha)
    features: context columns + "n"

    fit_unit: the level at which the measured response is fitted (the field-season
              itself, or the site-year when a field-season is one replicate block)

Broadbalk (Rothamsted, UK): Glendining & Poulton (2023), e-RA dataset
    https://doi.org/10.23637/rbk1-yld6822-01, CC BY 4.0.
    Contains data supplied by Rothamsted Research.
PRNT maize trials (US Midwest): Ransom et al. (2021), Agron. J.,
    https://doi.org/10.1002/agj2.20812; data on Dryad, CC0.
"""
from __future__ import annotations
import datetime as dt
import numpy as np, pandas as pd

from . import config as C

BROADBALK_DIR = C.DATA_RAW / "broadbalk" / "01-BKyld6822"
# the mineral-nitrogen series, all with P, K and Mg: strips 5-9 (0-192 kg N/ha
# since 1968) and strips 15, 16 (240 and 288 kg N/ha since 1985)
BB_STRIPS = [5, 6, 7, 8, 9, 15, 16]
BB_FIRST_YEAR = 1985          # all seven rates present; weather record starts in 1984
WEATHER = ["ctx_gdd", "ctx_rain_mm", "ctx_irrad_MJ", "ctx_tmax_mean", "ctx_tmin_mean",
           "ctx_hotdays", "ctx_aridity"]


def load_broadbalk():
    from . import simulate as S, build_dataset as B
    d = pd.read_csv(BROADBALK_DIR / "yield_data.csv")
    d = d[(d.cropping == "winter wheat") & d.strip.isin(BB_STRIPS) & (d.harvest_year >= BB_FIRST_YEAR)].copy()
    d["y"] = pd.to_numeric(d.grain, errors="coerce") * 1000.0          # t/ha at 85% DM -> kg/ha
    d["n"] = pd.to_numeric(d.total_fertilizer_n_amount, errors="coerce")
    d = d.dropna(subset=["y", "n"])
    d["unit"] = d.harvest_year.astype(str) + "_s" + d.section.astype(str)
    d["group"] = d.harvest_year.astype(int)
    # keep field-seasons in which the full series of rates was harvested
    full = d.groupby("unit").n.nunique()
    d = d[d.unit.isin(full[full == len(BB_STRIPS)].index)].copy()

    # ---- context: season weather (same NASA POWER record and summaries as the
    #      simulated benchmark) + what distinguishes the sections of the field ----
    site = [s for s in C.SITES if s[0] == "Rothamsted_UK"][0]
    wdp = S.get_weather(site)
    wx = {y: B.weather_features(site, int(y), wdp) for y in sorted(d.group.unique())}
    for k in WEATHER:
        d[k] = d.group.map(lambda y: wx[y][k])
    sow = pd.to_datetime(d.sow_date, errors="coerce")
    d["sow_days"] = [(s.date() - dt.date(int(y) - 1, 9, 1)).days if pd.notna(s) else np.nan
                     for s, y in zip(sow, d.harvest_year)]
    d["sow_days"] = d.sow_days.fillna(d.sow_days.median())
    d["first_wheat"] = (d.previous_crop.str.lower() != "winter wheat").astype(int)
    d["wheat_run"] = pd.to_numeric(d.year_of_wheat, errors="coerce").fillna(1).clip(upper=6)
    order = d.groupby("cultivar").harvest_year.min().sort_values().index
    d["cultivar_code"] = d.cultivar.map({c: i for i, c in enumerate(order)})
    d["section_code"] = d.section.astype(int)
    feats = WEATHER + ["sow_days", "first_wheat", "wheat_run", "cultivar_code", "section_code", "n"]
    d["fit_unit"] = d.unit                     # unreplicated strips: one response per field-season
    info = dict(name="Broadbalk", crop="winter wheat", group_label="season",
                n_units=int(d.unit.nunique()), n_fit_units=int(d.fit_unit.nunique()),
                n_groups=int(d.group.nunique()), n_rows=int(len(d)),
                rates=sorted(int(v) for v in d.n.unique()), years=(int(d.group.min()), int(d.group.max())),
                targets=["q75", "r96", "r144", "r192"])
    cols = ["unit", "fit_unit", "group", "n", "y", "harvest_year", "section", "strip", "cultivar"] + feats[:-1]
    return d[cols].reset_index(drop=True), feats, info


# ---------------------------------------------------------------------------
# PRNT maize nitrogen trials (US Midwest): Ransom et al. (2021), Agron. J.,
# https://doi.org/10.1002/agj2.20812 (data on Dryad, CC0); methods in Kitchen
# et al. (2017). 49 site-years (8 states, 2014-2016), randomised complete blocks
# with 4 replicates; 8 nitrogen rates (0-315 kg N/ha) applied at planting and the
# same 8 totals applied as a split (45 kg N/ha at planting + the rest at V9).
# ---------------------------------------------------------------------------
RANSOM_DIR = C.DATA_RAW / "ransom_corn"
RANSOM_SPLIT_TRTS = [1, 2, 9, 10, 11, 12, 13, 14]
CORN_WEATHER = ["wx_gdd", "wx_rain_mm", "wx_rain_early", "wx_rad_MJ", "wx_tmax_mean", "wx_tmin_mean", "wx_hotdays"]
CORN_SITE = ["lat", "lon", "slope", "prev_soybean", "tiled", "irrigated", "plant_doy", "seed_rate",
             "site_prod_high", "expect_yield", "clay", "sand", "toc", "ph", "cec"]


def _corn_weather(w, plant, harvest):
    """Season summaries from the daily record of the trial (planting to harvest)."""
    d = w[(w.Date >= plant) & (w.Date <= harvest)]
    gdd = ((d.Tmax.clip(upper=30.0) + d.Tmin.clip(lower=10.0)) / 2.0 - 10.0).clip(lower=0.0)
    early = d[d.Date < plant + pd.Timedelta(days=60)]
    return dict(wx_gdd=float(gdd.sum()), wx_rain_mm=float(d.Precp.sum()),
                wx_rain_early=float(early.Precp.sum()), wx_rad_MJ=float(d.SolarRad2.sum()),
                wx_tmax_mean=float(d.Tmax.mean()), wx_tmin_mean=float(d.Tmin.mean()),
                wx_hotdays=float((d.Tmax > 32.0).sum()))


def load_ransom(series="planting"):
    """series="planting": all nitrogen applied at planting (treatments 1-8);
    series="split": 45 kg N/ha at planting and the rest at V9 (same eight totals).
    All 49 site-years are used as published; nothing is excluded by hand. A block
    is a unit if all eight rates were harvested in it; the response of a site-year
    is fitted to all its plots (fit_unit = site-year)."""
    na = ["."]
    p = pd.read_excel(RANSOM_DIR / "8.Yield_Plant_Measurements.xlsx", sheet_name="All_Plant", na_values=na)
    p = p.rename(columns={"Trial#": "trial"})
    p = p[(p.Side_N_SI == 0) if series == "planting" else p.N_Trt.isin(RANSOM_SPLIT_TRTS)].copy()
    p["n"] = (p.Plant_N_SI + p.Side_N_SI).astype(float)
    p["y"] = pd.to_numeric(p.Yield_SY, errors="coerce")               # kg/ha at 15.5% moisture
    p = p.dropna(subset=["y", "n", "Block"])
    p["unit"] = p.trial.astype(int).astype(str) + "_b" + p.Block.astype(int).astype(str)
    p["fit_unit"] = p.trial.astype(int).astype(str)
    p["group"] = p.trial.astype(int)
    n_rates = p.n.nunique()
    full = p.groupby("unit").n.nunique()
    d = p[p.unit.isin(full[full == n_rates].index)].copy()

    h = pd.read_excel(RANSOM_DIR / "3.SiteHistoryandManagement_SI.xlsx", sheet_name="History_Management",
                      na_values=na).rename(columns={"Trial#": "trial"}).set_index("trial")
    w = pd.read_excel(RANSOM_DIR / "10.Weather.xlsx", sheet_name="All_Weather", na_values=na)
    w = w.rename(columns={"Trial#": "trial"}); w["Date"] = pd.to_datetime(w.Date)
    s = pd.read_excel(RANSOM_DIR / "1.Site_Characterization.xlsx", sheet_name="Site_Characterization", na_values=na)
    s = s.rename(columns={s.columns[0]: "trial"})
    top = s[s.Seq == 1].groupby("trial")[["Clay", "Sand", "TOC", "pH_water", "CEC"]].mean()

    yes = lambda v: 1.0 if str(v).strip().lower() == "yes" else (0.0 if str(v).strip().lower() == "no" else np.nan)
    ctx = {}
    for t in sorted(d.group.unique()):
        r = h.loc[t]
        plant, harvest = pd.to_datetime(r.PlantDate), pd.to_datetime(r.Harvestdate)
        c = _corn_weather(w[w.trial == t], plant, harvest)
        c.update(lat=float(r.Lat), lon=float(r.Long), slope=float(r.Slope),
                 prev_soybean=float(str(r.Crop1Back).strip().lower() == "soybean"),
                 tiled=yes(r.Tiled), irrigated=yes(r.Irrigated), plant_doy=float(plant.dayofyear),
                 seed_rate=float(r.SeedRate), site_prod_high=float(str(r.Site_Prod).strip().lower() == "high"),
                 expect_yield=float(r.ExpectYield2),
                 clay=float(top.Clay.get(t, np.nan)), sand=float(top.Sand.get(t, np.nan)),
                 toc=float(top.TOC.get(t, np.nan)), ph=float(top.pH_water.get(t, np.nan)),
                 cec=float(top.CEC.get(t, np.nan)))
        ctx[t] = c
    feats = CORN_WEATHER + CORN_SITE + ["n"]
    for k in feats[:-1]:
        d[k] = d.group.map(lambda t: ctx[t][k])
    label = "PRNT maize" + ("" if series == "planting" else " (split application)")
    info = dict(name=label, crop="maize", group_label="site-year",
                n_units=int(d.unit.nunique()), n_fit_units=int(d.fit_unit.nunique()),
                n_groups=int(d.group.nunique()), n_rows=int(len(d)),
                rates=sorted(int(v) for v in d.n.unique()), years=(int(d.Year.min()), int(d.Year.max())),
                targets=["q75", "r90", "r135", "r180"])
    cols = ["unit", "fit_unit", "group", "n", "y", "Year", "State", "Site", "Block"] + feats[:-1]
    return d[cols].reset_index(drop=True), feats, info
