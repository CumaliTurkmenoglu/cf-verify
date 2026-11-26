"""
E1 -- Yield predictor: blocked cross-validation (leave-one-year-out and
leave-one-site-out), Optuna tuning of LightGBM, final model, SHAP importances.
Outputs to results/metrics/.
"""
from __future__ import annotations
import json, joblib
import numpy as np, pandas as pd

from .. import config as C
from .. import predictor as P


def main(pilot=False):
    path = C.DATA_PROC / ("master_pilot.csv" if pilot else "master.csv")
    df = pd.read_csv(path)
    print(f"Loaded {path.name}: {df.shape}, sites={df.site.nunique()}, years={df.year.nunique()}")

    facs = P.model_factories()
    rows = []
    oof_store = {}
    for name, fac in facs.items():
        for cv_name, grp in [("LOYO", "year"), ("LOSO", "site")]:
            m, oof = P.blocked_cv(df, fac, grp)
            rows.append(dict(model=name, cv=cv_name, **{k: round(v, 4) for k, v in m.items()}))
            print(f"  {name:12s} {cv_name}: {m}")
            if name == "LightGBM":
                oof_store[cv_name] = oof
    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(C.METRICS / "predictor_cv.csv", index=False)

    # Optuna tuning of the primary model
    n_trials = 8 if pilot else 30
    best_params, best_rmse = P.optuna_tune_lgbm(df, n_trials=n_trials)
    print(f"  Optuna best LOYO-RMSE={best_rmse:.1f}  params={best_params}")
    json.dump({"best_params": best_params, "best_rmse": best_rmse},
              open(C.METRICS / "predictor_optuna.json", "w"), indent=2)

    # tuned LOYO metrics
    m_tuned, oof_tuned = P.blocked_cv(
        df, lambda: P.lgbm(**best_params, subsample_freq=1), "year")
    cv_df = pd.concat([cv_df, pd.DataFrame([dict(model="LightGBM-tuned", cv="LOYO",
                       **{k: round(v, 4) for k, v in m_tuned.items()})])], ignore_index=True)
    cv_df.to_csv(C.METRICS / "predictor_cv.csv", index=False)

    # final model on all data -- used ONLY for the descriptive global SHAP
    # attribution; recourse uses out-of-sample per-season models (common.setup)
    model = P.fit_final(df, best_params)
    joblib.dump(model, C.METRICS / "predictor_final.pkl")

    # save observed vs OOF (tuned LOYO) for parity plot
    pd.DataFrame({"observed": df[P.TARGET].values, "oof_pred": oof_tuned,
                  "site": df.site, "year": df.year}).to_csv(
        C.METRICS / "predictor_oof.csv", index=False)

    # SHAP importances (global) -- shows what drives yield but NOT what to change
    try:
        import shap
        expl = shap.TreeExplainer(model)
        Xs = df[P.FEATURES].sample(min(2000, len(df)), random_state=C.SEED)
        sv = expl.shap_values(Xs)
        imp = pd.DataFrame({"feature": P.FEATURES,
                            "mean_abs_shap": np.abs(sv).mean(axis=0)}
                           ).sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(C.METRICS / "shap_importance.csv", index=False)
        print("  SHAP importances saved.")
    except Exception as e:
        print("  SHAP skipped:", e)

    print("E1 done.")
    return cv_df


if __name__ == "__main__":
    import sys
    main(pilot="--pilot" in sys.argv)
