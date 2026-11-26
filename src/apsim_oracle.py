"""
Third independent crop-model oracle: APSIM Next Gen Wheat (built from source).

APSIM resolves water and nitrogen mechanistically with yet another formulation,
so it is a genuine independent oracle. To make the cross-model check a test of
model STRUCTURE (not of different fields or different management), every run uses
the SAME specification as WOFOST and DSSAT (config.py):
  * the shared generic loam (config.SOIL, 0-120 cm rooting depth; the template's
    two layers below 120 cm keep the bottom-layer properties but carry no roots),
  * the same initial soil water (per-site fraction of PAW) and initial nitrate,
  * the same constant CO2, the same NASA POWER weather,
  * sowing ON the counterfactual's date (no conditional sowing rule),
  * the same split urea dressings and the same irrigation events,
  * a European winter-wheat cultivar (UK 'Claire'), cf. DSSAT's UK 'Maris Fundin'.

The default APSIM template (heavy clay, profile full at start, all N at sowing,
rainfed, conditional sowing, Australian spring cultivar 'Hartog', CO2 350 ppm)
is edited directly as JSON -- robust to apsimNGpy API changes -- and all runs of a
batch are packed as separate Simulation nodes into ONE .apsimx file that
Models.exe executes in parallel.
"""
from __future__ import annotations
import copy, datetime as dt, json, os, sqlite3, subprocess, uuid
from pathlib import Path
import numpy as np, pandas as pd

from . import config as C
from . import simulate as S

# folder that contains the APSIM Next Generation binaries (Models.exe); set the
# environment variable APSIM_BIN, or put the build in <home>/apsim_bin
APSIM_BIN = Path(os.environ.get("APSIM_BIN", str(Path.home() / "apsim_bin")))
MODELS_EXE = APSIM_BIN / "Models.exe"
TEMPLATE_ORIG = C.DATA_RAW / "apsim_wheat_template_original.apsimx"  # APSIM default 'Wheat' (v168)
TEMPLATE = C.DATA_RAW / "apsim_wheat_template_upgraded.apsimx"       # upgraded to the binary's format
MET_DIR = C.DATA_RAW / "apsim_met"
MET_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = C.DATA_RAW / "apsim_runs"
WORK_DIR.mkdir(parents=True, exist_ok=True)
CULTIVAR = "Claire"
SOW_DEPTH_MM, ROW_SPACING_MM, FERT_DEPTH_MM = 30.0, 150.0, 50.0   # = DSSAT settings
N_TEMPLATE_LAYERS = 7      # template thickness: 150,150,300,300,300 | 300,300 mm


# ---------------------------------------------------------------------------
# weather
# ---------------------------------------------------------------------------
def _write_met(site):
    name, lat, lon, region = site
    MET_DIR.mkdir(parents=True, exist_ok=True)
    path = MET_DIR / f"{name}.met"
    if path.exists():
        txt = path.read_text()
        if f"co2 = {C.CO2_PPM:.1f}" in txt:          # rebuild files from older versions
            return str(path)
    wdp = S.get_weather(site)
    rows = []
    for yr in range(min(C.YEARS) - 2, max(C.YEARS) + 1):
        d0 = dt.date(yr, 1, 1)
        for k in range((dt.date(yr, 12, 31) - d0).days + 1):
            d = d0 + dt.timedelta(days=k)
            try:
                w = wdp(d)
            except Exception:
                continue
            rows.append((yr, d.timetuple().tm_yday, w.IRRAD / 1e6, w.TMAX, w.TMIN, w.RAIN * 10.0))
    df = pd.DataFrame(rows, columns=["year", "day", "radn", "maxt", "mint", "rain"])
    tmean = (df.maxt + df.mint) / 2
    mon = pd.to_datetime(df.year.astype(str) + df.day.astype(str), format="%Y%j").dt.month
    mm = tmean.groupby(mon).mean()
    with open(path, "w") as f:
        f.write("[weather.met.weather]\n")
        f.write(f"latitude = {lat} (DECIMAL DEGREES)\n")
        f.write(f"longitude = {lon} (DECIMAL DEGREES)\n")
        f.write(f"tav = {float(tmean.mean()):.2f} (oC)\n")
        f.write(f"amp = {float(mm.max() - mm.min()):.2f} (oC)\n")
        f.write(f"co2 = {C.CO2_PPM:.1f} (ppm)\n")
        f.write("year day radn maxt mint rain\n")
        f.write("() () (MJ/m2) (oC) (oC) (mm)\n")
        for r in df.itertuples(index=False):
            f.write(f"{int(r.year)} {int(r.day)} {r.radn:.2f} {r.maxt:.2f} {r.mint:.2f} {r.rain:.2f}\n")
    return str(path)


# ---------------------------------------------------------------------------
# template editing (JSON)
# ---------------------------------------------------------------------------
def _find(node, type_name, name=None, out=None):
    out = [] if out is None else out
    t = node.get("$type", "").split(",")[0]
    if t == type_name and (name is None or node.get("Name") == name):
        out.append(node)
    for c in node.get("Children", []) or []:
        _find(c, type_name, name, out)
    return out


def _one(node, type_name, name=None):
    hits = _find(node, type_name, name)
    if len(hits) != 1:
        raise RuntimeError(f"APSIM template: expected one {type_name} {name or ''}, found {len(hits)}")
    return hits[0]


def _extend7(vals):
    """5 shared layers -> 7 template layers (bottom-layer values repeated)."""
    v = list(vals)
    return v + [v[-1]] * (N_TEMPLATE_LAYERS - len(v))


def _upgraded_template():
    """The stock template is an older file format; APSIM runs its format
    converters on load, which silently DROPPED the Operations we add in the
    current format (no sowing -> no yield). So upgrade the template once with
    the installed binary and edit the JSON in the binary's own format."""
    if not TEMPLATE.exists():
        import shutil
        shutil.copy(TEMPLATE_ORIG, TEMPLATE)
        p = subprocess.run([str(MODELS_EXE), str(TEMPLATE), "--upgrade"],
                           capture_output=True, text=True)
        if p.returncode != 0:
            TEMPLATE.unlink(missing_ok=True)
            raise RuntimeError("APSIM template upgrade failed: " + (p.stderr or p.stdout)[-400:])
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def _base_simulation(site_name):
    """Template Simulation node edited to the shared field specification."""
    d = _upgraded_template()
    sim = _one(d, "Models.Core.Simulation")
    thick = _one(sim, "Models.Soils.Physical")["Thickness"]
    expected = [10.0 * t for t in C.SOIL["thick_cm"]]
    if [float(x) for x in thick[:5]] != expected or len(thick) != N_TEMPLATE_LAYERS:
        raise RuntimeError(f"unexpected APSIM template layering {thick}")
    SO = C.SOIL
    ll, dul, sat = _extend7(SO["ll"]), _extend7(SO["dul"]), _extend7(SO["sat"])
    ph = _one(sim, "Models.Soils.Physical")
    ph["LL15"], ph["DUL"], ph["SAT"] = ll, dul, sat
    ph["BD"] = _extend7(SO["bd"])
    ph["KS"] = _extend7(SO["ks_mm_d"])
    ph["AirDry"] = [0.5 * ll[0], 0.8 * ll[1]] + ll[2:]
    crop = _one(sim, "Models.Soils.SoilCrop", "WheatSoil")
    crop["LL"] = ll
    crop["XF"] = [1.0] * 5 + [0.0] * (N_TEMPLATE_LAYERS - 5)     # roots only to 120 cm
    sw = C.init_sw_layers(site_name)
    water = _one(sim, "Models.Soils.Water")
    water["InitialValues"] = _extend7(sw)
    org = _one(sim, "Models.Soils.Organic")
    if "Carbon" in org:
        org["Carbon"] = _extend7(SO["oc"])
    no3 = _one(sim, "Models.Soils.Solute", "NO3")
    no3["InitialValues"] = [C.init_no3_ppm()] * 5 + [0.0] * (N_TEMPLATE_LAYERS - 5)
    no3["InitialValuesUnits"] = 0                                   # ppm
    for nm in ("NH4", "Urea"):
        _one(sim, "Models.Soils.Solute", nm)["InitialValues"] = [0.0] * N_TEMPLATE_LAYERS
    # management is fully prescribed by Operations: switch off template rules
    for nm in ("Sow using a variable rule", "Fertilise at sowing"):
        _one(sim, "Models.Manager", nm)["Enabled"] = False
    field = _one(sim, "Models.Core.Zone", "Field")
    field["Children"].append({"$type": "Models.Irrigation, Models", "Name": "Irrigation",
                              "ResourceName": None, "Enabled": True, "ReadOnly": False})
    field["Children"].append({"$type": "Models.Operations, Models", "Name": "Operations",
                              "OperationsList": [], "ResourceName": None,
                              "Enabled": True, "ReadOnly": False, "Children": []})
    for g in _find(sim, "Models.Graph"):                            # not needed
        sim["Children"].remove(g)
    return d, sim


def _op(date, action):
    ds = date.strftime("%Y-%m-%d")
    return {"$type": "Models.Operation, Models", "Enabled": True, "Date": ds,
            "Action": action, "Line": f"{ds} {action}"}


def _configure(sim, run_name, met_path, year, mgmt):
    sow = S.sowing_date(year, mgmt["sowing_doy"])
    sim["Name"] = run_name
    clock = _one(sim, "Models.Clock")
    clock["Start"] = (sow - dt.timedelta(days=C.SIM_START_BEFORE_SOWING_D)).strftime("%Y-%m-%dT00:00:00")
    clock["End"] = (sow + dt.timedelta(days=340)).strftime("%Y-%m-%dT00:00:00")
    _one(sim, "Models.Climate.Weather")["FileName"] = met_path
    ops = [_op(sow, f"[Wheat].Sow(cultivar: {CULTIVAR}, population: {C.PLANT_POP_M2:.1f}, "
                    f"depth: {SOW_DEPTH_MM:.1f}, rowSpacing: {ROW_SPACING_MM:.1f})")]
    n_total = float(mgmt["n_total"])
    if n_total > 1e-6:
        for d, frac in C.N_SPLIT:
            ops.append(_op(sow + dt.timedelta(days=d),
                           f"[Fertiliser].Apply(amount: {frac * n_total:.3f}, "
                           f"type: UreaN, depth: {FERT_DEPTH_MM:.1f})"))
    irr = float(mgmt["irrig_total"])
    if irr > 1e-6:
        for d in C.IRRIG_DAYS:
            ops.append(_op(sow + dt.timedelta(days=d),
                           f"[Irrigation].Apply(amount: {irr / len(C.IRRIG_DAYS):.3f}, "
                           f"efficiency: {C.IRRIG_EFFICIENCY:.2f})"))
    _one(sim, "Models.Operations")["OperationsList"] = ops


# ---------------------------------------------------------------------------
# batch execution
# ---------------------------------------------------------------------------
def apsim_batch(site, runs, keep_files=False):
    """runs: list of (key, year, mgmt). Returns {key: grain yield kg/ha or nan}.
    All runs share one site (one weather file, one initial state)."""
    if not runs:
        return {}
    name = site[0]
    met = _write_met(site)
    doc, base = _base_simulation(name)
    sims_node = doc
    sims_node["Children"] = [c for c in sims_node["Children"]
                             if c.get("$type", "").split(",")[0] != "Models.Core.Simulation"]
    names = {}
    for i, (key, year, mgmt) in enumerate(runs):
        sim = copy.deepcopy(base)
        rn = f"r{i:05d}"
        _configure(sim, rn, met, int(year), mgmt)
        sims_node["Children"].insert(len(sims_node["Children"]) - 1, sim)  # before DataStore
        names[rn] = key
    tag = f"{name}_{uuid.uuid4().hex[:8]}"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    fpath = WORK_DIR / f"{tag}.apsimx"
    fpath.write_text(json.dumps(doc), encoding="utf-8")
    proc = subprocess.run([str(MODELS_EXE), str(fpath)], capture_output=True, text=True)
    db = fpath.with_suffix(".db")
    out = {k: np.nan for k in names.values()}
    if db.exists():
        con = sqlite3.connect(str(db))
        try:
            rep = pd.read_sql("SELECT r.SimulationID, s.Name AS sim, r.Yield FROM Report r "
                              "JOIN _Simulations s ON r.SimulationID = s.ID", con)
            for sim_name, g in rep.groupby("sim"):
                if sim_name in names:
                    y = float(g["Yield"].max())
                    out[names[sim_name]] = y if y > 0 else np.nan
        finally:
            con.close()
    elif proc.returncode != 0:
        print("  apsim batch failed:", (proc.stderr or proc.stdout)[-400:])
    if not keep_files:
        for p in (fpath, db, fpath.with_suffix(".db-shm"), fpath.with_suffix(".db-wal")):
            try:
                p.unlink()
            except OSError:
                pass
    return out


def apsim_yield(site, year, mgmt):
    """Single run (convenience; batches are much faster)."""
    return apsim_batch(site, [("one", year, mgmt)])["one"]


if __name__ == "__main__":
    s = [x for x in C.SITES if x[0] == "Toulouse_FR"][0]
    runs = [(f"N{n}", 2015, dict(sowing_doy=295, n_total=n, irrig_total=0)) for n in (0, 80, 160, 240)]
    runs.append(("N160_irr150", 2015, dict(sowing_doy=295, n_total=160, irrig_total=150)))
    print(apsim_batch(s, runs, keep_files=True))
