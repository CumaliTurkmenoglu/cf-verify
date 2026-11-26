"""
Counterfactual evaluation metrics, including the study's distinctive
simulator-based metrics (validity@sim, verification gap).
"""
from __future__ import annotations
import numpy as np
from . import objectives as O


def cf_descriptors(pred, m0, cf, y0_pred, y_target):
    """Model-side descriptors of a single counterfactual."""
    yp = float(pred.predict(cf[None, :])[0])
    return dict(
        pred_gain=yp - y0_pred,
        valid_model=float(yp >= y_target),
        sparsity=float(O.f_sparsity(cf[None, :], m0)[0]),
        proximity=float(O.f_proximity(cf[None, :], m0)[0]),
        cost=float(O.f_cost(cf[None, :], m0)[0]),
        n_surplus=float(O.f_nsurplus(cf[None, :], np.array([yp]))[0]),
        d_sowing=float(cf[O._IDX["sowing_doy"]] - m0[O._IDX["sowing_doy"]]),
        d_n=float(cf[O._IDX["n_total"]] - m0[O._IDX["n_total"]]),
        d_irr=float(cf[O._IDX["irrig_total"]] - m0[O._IDX["irrig_total"]]),
        pred_yield=yp,
    )


def hypervolume(F, ref):
    """Hypervolume of a minimisation front vs reference point (pymoo)."""
    try:
        from pymoo.indicators.hv import HV
        F = np.atleast_2d(F)
        # keep points dominated by ref
        mask = np.all(F <= ref, axis=1)
        if mask.sum() == 0:
            return 0.0
        return float(HV(ref_point=np.asarray(ref, float))(F[mask]))
    except Exception:
        return np.nan


def diversity(X):
    """Mean pairwise normalised distance among a CF set (levers)."""
    if X is None or len(X) < 2:
        return 0.0
    Xn = (X - O._LO) / O._RANGE
    from scipy.spatial.distance import pdist
    return float(pdist(Xn).mean())
