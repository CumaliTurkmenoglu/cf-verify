"""
Process-based crop simulator wrapper (PCSE / WOFOST 8.1, N- and water-limited).

Serves a DUAL role in this study:
  1. Data generator  -> builds the (context, management -> yield) master table.
  2. Verification oracle -> re-simulates counterfactuals to measure REALISED yield.

Public API
----------
get_weather(site)                         -> cached weather data provider
simulate_yield(site, year, mgmt, ...)     -> dict with 'yield_kgha' and diagnostics
"""
from __future__ import annotations
import pickle, logging, datetime as dt, warnings
import numpy as np

from . import config as C

warnings.filterwarnings("ignore")


def _silence_pcse_logging():
    """PCSE logs every phenology/management event to a rotating file. With many
    parallel worker processes on Windows the rotation collides ("Logging error"
    storms), which slowed runs ~10x and crashed workers. Results do not depend on
    these logs, so keep only errors and drop PCSE's file handlers."""
    lg = logging.getLogger("pcse")
    lg.setLevel(logging.ERROR)
    for h in list(lg.handlers):
        if isinstance(h, logging.FileHandler):
            lg.removeHandler(h)


_silence_pcse_logging()

# Relax PCSE's daily-rainfall / wind sanity bounds AT IMPORT TIME. This must run
# before any weather is constructed OR unpickled from cache, because PCSE
# re-validates ranges on unpickling. NASA POWER contains rare very-wet days
# (monsoon sites) that WOFOST's water balance handles via runoff/free drainage.
try:
    from pcse.base.weather import WeatherDataContainer as _WDC
    _WDC.ranges["RAIN"] = (0, 100)
    _WDC.ranges["WIND"] = (0, 200)
except Exception:
    pass

# --- lazy PCSE imports (resolved at first use so the module imports cheaply) ---
_PCSE = {}


def _load_pcse():
    if _PCSE:
        return _PCSE
    import pcse
    _silence_pcse_logging()          # pcse attaches its handlers on import
    from pcse.input import (YAMLCropDataProvider, DummySoilDataProvider,
                            WOFOST81SiteDataProvider_Classic,
                            NASAPowerWeatherDataProvider)
    from pcse.base import ParameterProvider
    from pcse.models import Wofost81_NWLP_CWB_CNB as WofostNWLP

    # pass the model so the WOFOST 8.1 (N-enabled) crop parameter branch is used
    cropd = YAMLCropDataProvider(model=WofostNWLP)
    cropd.set_active_crop(C.CROP_NAME, C.CROP_VARIETY)

    _PCSE.update(dict(
        pcse=pcse,
        YAMLCropDataProvider=YAMLCropDataProvider,
        SiteDataProvider=WOFOST81SiteDataProvider_Classic,
        DummySoilDataProvider=DummySoilDataProvider,
        ParameterProvider=ParameterProvider,
        NASAPowerWeatherDataProvider=NASAPowerWeatherDataProvider,
        WofostNWLP=WofostNWLP,
        cropd=cropd,
    ))
    return _PCSE


# ---------------------------------------------------------------------------
# Weather (real NASA POWER data, cached to disk per site)
# ---------------------------------------------------------------------------
def get_weather(site):
    name, lat, lon, region = site
    cache = C.WEATHER_CACHE / f"{name}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    P = _load_pcse()
    wdp = P["NASAPowerWeatherDataProvider"](latitude=lat, longitude=lon)
    with open(cache, "wb") as fh:
        pickle.dump(wdp, fh)
    return wdp


# ---------------------------------------------------------------------------
# Soil / site parameters, taken from the SHARED specification in config.SOIL so
# that WOFOST, DSSAT and APSIM simulate the same field. WOFOST's classic water
# balance is single-layer, so it uses the thickness-weighted profile means.
# ---------------------------------------------------------------------------
def _soil_params():
    P = _load_pcse()
    soil = P["DummySoilDataProvider"]()
    soil.update(dict(SMW=C.soil_weighted("ll"), SMFCF=C.soil_weighted("dul"),
                     SM0=C.soil_weighted("sat"), CRAIRC=0.06,
                     RDMSOL=C.ROOT_DEPTH_CM, K0=10.0, SOPE=1.0, KSUB=1.0))
    return soil


def initial_wav_cm(site_name):
    """Initial plant-available water in the rootable profile (cm)."""
    return C.INIT_PAW_FRAC[site_name] * C.paw_total_cm()


def _site_params(site_name):
    P = _load_pcse()
    return P["SiteDataProvider"](WAV=initial_wav_cm(site_name),
                                 NAVAILI=C.INIT_NO3_KGHA, CO2=C.CO2_PPM)


def derive_init_paw_frac():
    """Reproduce config.INIT_PAW_FRAC from the cached weather (see config)."""
    out = {}
    for s in C.SITES:
        wdp = get_weather(s); ratios = []
        for y in C.YEARS:
            p = e = 0.0
            d0 = dt.date(y - 1, 8, 1)
            for k in range(61):
                w = wdp(d0 + dt.timedelta(days=k))
                p += w.RAIN * 10.0
                e += 0.0023 * (w.TEMP + 17.8) * np.sqrt(max(w.TMAX - w.TMIN, 0.0)) * (w.IRRAD / 1e6 * 0.408)
            ratios.append(p / e)
        out[s[0]] = round(0.35 + 0.65 * min(1.0, float(np.mean(ratios))), 2)
    return out


# ---------------------------------------------------------------------------
# Agromanagement builder: sowing date + N dressings + irrigation events
# ---------------------------------------------------------------------------
def _agromanagement(year, sowing_doy, n_total, irrig_total):
    # Winter wheat: sow in autumn of (harvest_year - 1); `year` = harvest year.
    sow = sowing_date(year, sowing_doy)
    camp_start = sow - dt.timedelta(days=C.SIM_START_BEFORE_SOWING_D)

    # N split for winter wheat (shared with DSSAT/APSIM via config.N_SPLIT):
    # 40% at tillering (late winter), 60% at stem elongation (spring).
    n_events = {sow + dt.timedelta(days=d): dict(N_amount=float(frac * n_total), N_recovery=0.7)
                for d, frac in C.N_SPLIT}
    timed = [dict(event_signal="apply_n", name="N", comment="",
                  events_table=[{d: v} for d, v in n_events.items()])]

    # irrigation: equal events at stem elongation / anthesis / grain fill
    irr_dates = [sow + dt.timedelta(days=d) for d in C.IRRIG_DAYS]
    irr_each_cm = (irrig_total / len(irr_dates)) / 10.0  # mm -> cm
    if irrig_total > 1e-6:
        irr_table = [{d: dict(amount=float(irr_each_cm), efficiency=C.IRRIG_EFFICIENCY)}
                     for d in irr_dates]
        timed.append(dict(event_signal="irrigate", name="irrig", comment="",
                          events_table=irr_table))

    agro = [{
        camp_start: {
            "CropCalendar": dict(
                crop_name=C.CROP_NAME, variety_name=C.CROP_VARIETY,
                crop_start_date=sow, crop_start_type="sowing",
                crop_end_date=None, crop_end_type="maturity", max_duration=330),
            "TimedEvents": timed,
            "StateEvents": None,
        }
    }]
    return agro


# ---------------------------------------------------------------------------
# Single simulation
# ---------------------------------------------------------------------------
def sowing_date(year, sowing_doy):
    """Autumn sowing date for harvest year `year` (shared by all crop models)."""
    return dt.date(year - 1, 1, 1) + dt.timedelta(days=int(round(sowing_doy)) - 1)


def simulate_yield(site, year, mgmt, wdp=None):
    """mgmt: dict with keys sowing_doy, n_total, irrig_total.
    Returns dict(yield_kgha, twso, lai_max, ok). Fully deterministic: the soil,
    initial water and initial N come from the shared config specification."""
    P = _load_pcse()
    name, lat, lon, region = site
    if wdp is None:
        wdp = get_weather(site)

    params = P["ParameterProvider"](
        cropdata=P["cropd"], soildata=_soil_params(), sitedata=_site_params(name))
    agro = _agromanagement(year, mgmt["sowing_doy"], mgmt["n_total"], mgmt["irrig_total"])

    try:
        model = P["WofostNWLP"](params, wdp, agro)
        model.run_till_terminate()
        out = model.get_output()
        summ = model.get_summary_output()
        twso = float(summ[0].get("TWSO") or 0.0) if summ else 0.0
        lai_series = [r.get("LAI") for r in out if r.get("LAI") is not None]
        lai_max = float(np.nanmax(lai_series)) if lai_series else 0.0
        return dict(yield_kgha=twso, twso=twso, lai_max=lai_max,
                    site=name, year=year, ok=True, **mgmt)
    except Exception as e:
        return dict(yield_kgha=np.nan, twso=np.nan, lai_max=np.nan,
                    site=name, year=year, ok=False, error=str(e)[:200], **mgmt)


if __name__ == "__main__":
    # smoke test on one site-year
    s = C.SITES[0]
    print("Fetching weather for", s[0], "...")
    wdp = get_weather(s)
    for n in (0, 80, 160, 240):
        r = simulate_yield(s, 2015, dict(sowing_doy=288, n_total=n, irrig_total=80), wdp)
        print(f"N={n:3d} -> yield={r['yield_kgha']:.0f} kg/ha  ok={r['ok']}"
              + ("" if r["ok"] else f"  ERR={r.get('error')}"))
