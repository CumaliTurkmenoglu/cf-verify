"""
Independent mechanistic crop-model oracle based on DSSAT CERES-Wheat
(bundled inside DSSATTools; no external install). Unlike AquaCrop, DSSAT models
NITROGEN mechanistically, so it is a genuine independent oracle for all three
levers (sowing date, nitrogen, irrigation). Used to re-simulate the
counterfactuals for cross-model verification (Phase 2).
"""
from __future__ import annotations
import datetime as dt
import numpy as np

from . import config as C
from . import simulate as S
from .dssat_patch import prepare as _dssat_prepare

# Prepare the DSSAT temp home + symlink patch ONCE, before the first DSSATTools
# import (its import-time file setup must run exactly once per process).
_dssat_prepare()
import DSSATTools as _D  # noqa: E402  (import after prepare on purpose)

CULTIVAR = "IB1015"     # Maris Fundin (UK winter wheat), CERES-Wheat


def _build_weather(wdp, start, end, lat, lon, elev=100.0):
    from DSSATTools import WeatherStation, WeatherRecord
    recs = []
    d = start
    while d <= end:
        try:
            w = wdp(d)
            recs.append(WeatherRecord(
                date=d, srad=float(w.IRRAD) / 1e6, tmax=float(w.TMAX),
                tmin=float(w.TMIN), rain=float(w.RAIN) * 10.0))
        except Exception:
            pass
        d += dt.timedelta(days=1)
    # constant CO2 shared with WOFOST/APSIM (read via SCOptions co2="W")
    return WeatherStation(table=recs, lat=lat, long=lon, insi="WSTA", elev=elev,
                          cco2=C.CO2_PPM)


def _layer_bottoms_cm():
    out, top = [], 0.0
    for t in C.SOIL["thick_cm"]:
        top += t; out.append(top)
    return out


def _build_soil():
    """The shared generic loam profile (config.SOIL), 5 layers to 120 cm."""
    from DSSATTools import SoilLayer, SoilProfile
    S_ = C.SOIL
    rgf = [1.0, 0.8, 0.5, 0.3, 0.1]           # DSSAT root-growth weighting
    layers = [SoilLayer(slb=b, slll=S_["ll"][i], sdul=S_["dul"][i], ssat=S_["sat"][i],
                        srgf=rgf[i], sbdm=S_["bd"][i], sloc=S_["oc"][i])
              for i, b in enumerate(_layer_bottoms_cm())]
    return SoilProfile(table=layers, name="GENLOAM001", salb=0.13, slu1=6.0,
                       sldr=0.5, slro=61.0, slnf=1.0, slpf=1.0)


def _initial_conditions(site_name, icdat):
    """Same starting state as WOFOST/APSIM: per-site fraction of plant-available
    water in every layer and INIT_NO3_KGHA of nitrate-N spread over 0-120 cm."""
    from DSSATTools.filex import InitialConditions, InitialConditionsLayer
    sw = C.init_sw_layers(site_name); no3 = C.init_no3_ppm()
    table = [InitialConditionsLayer(icbl=b, sh2o=sw[i], snh4=0.0, sno3=no3)
             for i, b in enumerate(_layer_bottoms_cm())]
    return InitialConditions(pcr="WH", icdat=icdat, table=table)


def dssat_yield(site, year, mgmt, wdp=None):
    """Return DSSAT CERES-Wheat grain yield (kg/ha) for one (site, year, mgmt)."""
    from DSSATTools import DSSAT
    from DSSATTools.crop import Wheat
    from DSSATTools.filex import (Planting, SimulationControls, SCGeneral,
                                  SCOptions, SCManagement,
                                  Fertilizer, FertilizerEvent, Irrigation,
                                  IrrigationEvent, Field)
    name, lat, lon, region = site
    if wdp is None:
        wdp = S.get_weather(site)
    sow = S.sowing_date(year, mgmt["sowing_doy"])
    sim_start = sow - dt.timedelta(days=C.SIM_START_BEFORE_SOWING_D)
    sim_end = sow + dt.timedelta(days=330)

    wsta = _build_weather(wdp, sim_start, sim_end, lat, lon)
    soil = _build_soil()
    field = Field(id_field="AGRO0001", wsta=wsta, id_soil=soil,
                  flob=0, fldd=0, flds=0, fldt="DR000")
    cultivar = Wheat(CULTIVAR)
    pop = C.PLANT_POP_M2
    planting = Planting(pdate=sow, ppop=pop, ppoe=pop, plme="S", plds="R",
                        plrs=15, plrd=0, pldp=3)

    # urea split on the shared dates/fractions (config.N_SPLIT)
    n_total = float(mgmt["n_total"])
    fe = None
    if n_total > 1e-6:
        fe = Fertilizer(table=[
            FertilizerEvent(fdate=sow + dt.timedelta(days=d), fmcd="FE005",
                            facd="AP002", fdep=5, famn=frac * n_total)
            for d, frac in C.N_SPLIT])
    irr = float(mgmt["irrig_total"])
    ir = None
    if irr > 1e-6:
        idates = [sow + dt.timedelta(days=d) for d in C.IRRIG_DAYS]
        ir = Irrigation(efir=C.IRRIG_EFFICIENCY,
                        table=[IrrigationEvent(idate=d, irval=irr / len(idates), irop="IR004")
                               for d in idates])

    sc = SimulationControls(
        general=SCGeneral(sdate=sim_start),
        options=SCOptions(water="Y", nitro="Y", co2="W"),
        management=SCManagement(plant="R", irrig="R", ferti="R", harvs="M"))
    ic = _initial_conditions(name, sim_start)

    dssat = DSSAT()
    try:
        res = dssat.run_treatment(field=field, cultivar=cultivar, planting=planting,
                                  simulation_controls=sc, fertilizer=fe, irrigation=ir,
                                  initial_conditions=ic, verbose=False)
        y = float(res.get("harwt", np.nan))
        return y if y and y > 0 else np.nan
    except Exception:
        return np.nan
    finally:
        try:
            dssat.close()
        except Exception:
            pass


if __name__ == "__main__":
    s = [x for x in C.SITES if x[0] == "Toulouse_FR"][0]
    wdp = S.get_weather(s)
    print("== N response (sow=294, irr=40) ==")
    for n in (0, 80, 160, 240):
        y = dssat_yield(s, 2015, dict(sowing_doy=294, n_total=n, irrig_total=40), wdp)
        print(f"  N={n:3d} -> {y:.0f} kg/ha")
    cs = [x for x in C.SITES if x[0] == "Cordoba_ES"][0]
    wc = S.get_weather(cs)
    print("== irrigation response (Cordoba, sow=302, N=160) ==")
    for irr in (0, 100, 250):
        y = dssat_yield(cs, 2015, dict(sowing_doy=302, n_total=160, irrig_total=irr), wc)
        print(f"  irr={irr:3d} -> {y:.0f} kg/ha")
