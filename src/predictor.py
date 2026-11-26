"""
Yield predictor training with blocked cross-validation (leave-one-year-out and
leave-one-site-out) to guard against temporal/spatial leakage, plus Optuna
hyper-parameter optimisation for the primary LightGBM model.
"""
from __future__ import annotations
import json, warnings
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb

from . import config as C

warnings.filterwarnings("ignore")

CONTEXT_FEATURES = ["lat", "ctx_gdd", "ctx_rain_mm", "ctx_irrad_MJ",
                    "ctx_tmax_mean", "ctx_tmin_mean", "ctx_hotdays", "ctx_aridity"]
FEATURES = CONTEXT_FEATURES + C.LEVER_NAMES
TARGET = "yield_kgha"


def _metrics(y, yhat):
    return dict(R2=r2_score(y, yhat),
                RMSE=float(np.sqrt(mean_squared_error(y, yhat))),
                MAE=float(mean_absolute_error(y, yhat)))


def blocked_cv(df, model_factory, group_col):
    logo = LeaveOneGroupOut()
    X = df[FEATURES].values; y = df[TARGET].values; g = df[group_col].values
    oof = np.zeros(len(y))
    for tr, te in logo.split(X, y, g):
        m = model_factory()
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    return _metrics(y, oof), oof


# LightGBM / XGBoost results can depend on the thread count; fixing it (and
# LightGBM's deterministic mode) makes every trained model identical across runs.
_LGB_DET = dict(deterministic=True, force_row_wise=True, n_jobs=C.MODEL_THREADS,
                random_state=C.SEED, verbose=-1)


def lgbm(**params):
    p = dict(_LGB_DET); p.update(params)
    return lgb.LGBMRegressor(**p)


def model_factories():
    return {
        "LightGBM": lambda: lgbm(n_estimators=600, learning_rate=0.05, num_leaves=63,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
        "XGBoost": lambda: xgb.XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=6, tree_method="hist",
            subsample=0.8, colsample_bytree=0.8, random_state=C.SEED, verbosity=0,
            n_jobs=C.MODEL_THREADS),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=400, n_jobs=C.MODEL_THREADS, random_state=C.SEED),
        "MLP": lambda: Pipeline([("s", StandardScaler()),
                                 ("m", MLPRegressor(hidden_layer_sizes=(128, 64),
                                  max_iter=400, random_state=C.SEED))]),
    }


def optuna_tune_lgbm(df, n_trials=40):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X = df[FEATURES].values; y = df[TARGET].values; g = df["year"].values
    logo = LeaveOneGroupOut()

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 300, 1200),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 127),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 60),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            subsample_freq=1)
        oof = np.zeros(len(y))
        for tr, te in logo.split(X, y, g):
            m = lgbm(**params); m.fit(X[tr], y[tr]); oof[te] = m.predict(X[te])
        return np.sqrt(mean_squared_error(y, oof))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=C.SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


def fit_final(df, params=None):
    params = params or {}
    base = dict(n_estimators=800, learning_rate=0.05, num_leaves=63,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
    base.update(params)
    m = lgbm(**base)
    m.fit(df[FEATURES].values, df[TARGET].values)
    return m


# ---------------------------------------------------------------------------
# Out-of-sample surrogates for recourse. A query in harvest year y is advised
# with a model that never saw season y (PREDICTOR_MODE="loyo"), mirroring
# deployment; "insample" reproduces the original (leaky) design.
# ---------------------------------------------------------------------------
MODELS_DIR = C.METRICS / "models"


def tuned_params():
    p = C.METRICS / "predictor_optuna.json"
    return json.load(open(p))["best_params"] if p.exists() else {}


def _fit_kind(kind, d):
    if kind == "LightGBM":
        return fit_final(d, tuned_params())
    m = model_factories()[kind]()
    m.fit(d[FEATURES].values, d[TARGET].values)
    return m


def recourse_models(df, years, kind="LightGBM", n_jobs=1):
    """{year: model} used to generate recourse for queries in that year. Cached
    on disk (results/metrics/models/) so every experiment uses identical models."""
    import joblib
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    years = sorted({int(y) for y in years})
    if C.PREDICTOR_MODE == "insample":
        path = MODELS_DIR / f"{kind}_all.pkl"
        if not path.exists():
            joblib.dump(_fit_kind(kind, df), path)
        m = joblib.load(path)
        return {y: m for y in years}
    if C.PREDICTOR_MODE != "loyo":
        raise ValueError(C.PREDICTOR_MODE)
    todo = [y for y in years if not (MODELS_DIR / f"{kind}_loyo_{y}.pkl").exists()]
    if todo:
        from joblib import Parallel, delayed
        fitted = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_fit_kind)(kind, df[df.year != y]) for y in todo)
        for y, m in zip(todo, fitted):
            joblib.dump(m, MODELS_DIR / f"{kind}_loyo_{y}.pkl")
    return {y: joblib.load(MODELS_DIR / f"{kind}_loyo_{y}.pkl") for y in years}


def single_thread(model):
    """Inside parallel workers, predict single-threaded (avoids oversubscription;
    tree-model predictions do not depend on the thread count)."""
    try:
        if hasattr(model, "set_params") and "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)
    except Exception:
        pass
    return model
