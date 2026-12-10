#!/usr/bin/env python3


"""
Fit GRB optical/NIR light curves with single, broken, or double-broken
power-law models.

Input CSV columns expected:
    Times
    Filt
    Freqs
    Fluxes
    FluxErrs
    UL

--common fits one temporal power law to several bands at once. The
indices and break times are shared. Each band has its own normalization.
Bands omitted from the fit are still plotted on that same shape.

Example:
    python fit_lightcurve.py data/GRB260924A.csv --model single
        -> output/GRB260924A_<bands>_single.pdf

    python fit_lightcurve.py data/GRB260924A.csv --model broken \
        --bands g r z J
        -> output/GRB260924A_g_r_z_J_broken.pdf

    python fit_lightcurve.py data/GRB260924A.csv --model double \
        --break-epoch 1e5
        -> one break fixed at 1e5 s; the other break is free

    python fit_lightcurve.py data/GRB260924A.csv --model broken --common
        -> one broken power law shared by every band in the file

    python fit_lightcurve.py data/GRB260924A.csv --model broken --common \
        --bands g r z
        -> g, r, and z share the temporal indices and break time;
           every band in the file is drawn on one plot with that power law

    python fit_lightcurve.py data/GRB260924A.csv --model broken --common \
        --spectrum
        -> also writes the model spectrum at six log-spaced times from 1e3 s to 1e6 s,
           fit with a broken power law (radio–optical and optical–X-ray)

    python fit_lightcurve.py data/GRB260924A.csv --model broken \
        --start-time 1e3 --end-time 1e6
        -> only observations with 1e3 s < t < 1e6 s are used

    The per-band figure is also accompanied by one plot of every fitted
    band together. Colors and flux multipliers come from
    lc_plot_settings_default. Each segment is labeled with alpha, and
    each band is also labeled with its reduced chi-squared.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scipy.optimize import least_squares

from lc_plot_settings import lc_plot_settings_default


# ============================================================
# Constants
# ============================================================

LN10 = np.log(10.0)

# Six observer times, equally spaced in log t from 1e3 s to 1e6 s.
SPECTRUM_EPOCHS_S = [220000]  # np.logspace(3, 6, 4)

# Radio includes mm and sub-mm. X-ray starts above the UV.
# NIR, optical, and UV lie between and hold the spectral break.
SPECTRUM_RADIO_HZ = 1.0e13
SPECTRUM_XRAY_HZ = 1.0e16


# ============================================================
# Power-law models
# ============================================================


def single_powerlaw(logt, logF0, alpha):
    """
    F = F0 * (t / 1 s)^(-alpha)

    In log10:
        logF = logF0 - alpha * logt
    """
    return logF0 - alpha * logt


def broken_powerlaw(logt, logF0, alpha1, alpha2, logtb):
    """
    Continuous broken power law.

    Before tb:
        F = F0 * t^(-alpha1)

    After tb:
        F = F(tb) * (t/tb)^(-alpha2)
    """

    yb = logF0 - alpha1 * logtb

    return np.where(logt <= logtb, logF0 - alpha1 * logt, yb - alpha2 * (logt - logtb))


def double_broken_powerlaw(logt, logF0, alpha1, alpha2, alpha3, logtb1, logtb2):
    """
    Continuous double-broken power law.

    alpha1 before tb1
    alpha2 between tb1 and tb2
    alpha3 after tb2
    """

    # Flux at first break
    yb1 = logF0 - alpha1 * logtb1

    # Flux at second break
    yb2 = yb1 - alpha2 * (logtb2 - logtb1)

    result = np.empty_like(logt)

    m1 = logt <= logtb1
    m2 = (logt > logtb1) & (logt <= logtb2)
    m3 = logt > logtb2

    result[m1] = logF0 - alpha1 * logt[m1]

    result[m2] = yb1 - alpha2 * (logt[m2] - logtb1)

    result[m3] = yb2 - alpha3 * (logt[m3] - logtb2)

    return result


def expand_params(params, model, logtb_fixed=None):
    """
    Insert a fixed break into the parameter vector used by the models.

    With no fixed break, params are already the full vector.

    Broken, fixed break:
        [logF0, alpha1, alpha2] -> [..., logtb_fixed]

    Double broken, fixed break:
        [logF0, alpha1, alpha2, alpha3, logtb_free]
        -> breaks ordered so tb1 <= tb2, one of them equal to the epoch.
    """

    params = np.asarray(params, dtype=float)

    if logtb_fixed is None:
        return params

    if model == "broken":
        return np.array([params[0], params[1], params[2], logtb_fixed])

    if model == "double":
        logtb1, logtb2 = np.sort([logtb_fixed, params[4]])

        return np.array([params[0], params[1], params[2], params[3], logtb1, logtb2])

    raise ValueError(f"A fixed break is not used with model: {model}")


def fixed_break_index(full_params, logtb_fixed):
    """Index of the break parameter that matches the forced epoch."""

    if len(full_params) == 4:
        return 3

    if abs(full_params[4] - logtb_fixed) <= abs(full_params[5] - logtb_fixed):
        return 4

    return 5


# ============================================================
# Initial guesses
# ============================================================


def initial_guess(logt, logf, model, logtb_fixed=None):
    """
    Construct robust initial guesses.

    The guesses are deliberately conservative because the optimizer
    is working in log-space.
    """

    logt_min = np.min(logt)
    logt_max = np.max(logt)

    logf_med = np.median(logf)

    # --------------------------------------------------------
    # Single power law
    # --------------------------------------------------------

    if model == "single":
        # Estimate slope using endpoints
        if len(logt) >= 2 and np.ptp(logt) > 0:
            alpha = -((logf[-1] - logf[0]) / (logt[-1] - logt[0]))

        else:
            alpha = 1.0

        alpha = np.clip(alpha, -5.0, 5.0)

        # Estimate normalization
        logF0 = np.median(logf + alpha * logt)

        return np.array([logF0, alpha])

    # --------------------------------------------------------
    # Broken power law
    # --------------------------------------------------------

    elif model == "broken":
        # Break near middle of time range, unless one epoch is forced.
        logtb = np.median(logt) if logtb_fixed is None else logtb_fixed

        # Estimate slopes independently on either side
        before = logt <= logtb
        after = logt > logtb

        if np.sum(before) >= 2:
            alpha1 = -np.polyfit(logt[before], logf[before], 1)[0]

        else:
            alpha1 = 1.0

        if np.sum(after) >= 2:
            alpha2 = -np.polyfit(logt[after], logf[after], 1)[0]

        else:
            alpha2 = alpha1

        alpha1 = np.clip(alpha1, -5.0, 5.0)
        alpha2 = np.clip(alpha2, -5.0, 5.0)

        logF0 = np.median(logf + alpha1 * logt)

        if logtb_fixed is not None:
            return np.array([logF0, alpha1, alpha2])

        return np.array([logF0, alpha1, alpha2, logtb])

    # --------------------------------------------------------
    # Double broken power law
    # --------------------------------------------------------

    elif model == "double":
        if logtb_fixed is None:
            # Divide the logarithmic time range into thirds
            logtb1 = logt_min + (logt_max - logt_min) / 3.0
            logtb2 = logt_min + 2.0 * (logt_max - logt_min) / 3.0

        else:
            # Put the free break on the side of the epoch with more data.
            left_span = logtb_fixed - logt_min
            right_span = logt_max - logtb_fixed

            if right_span >= left_span:
                logtb_free = logtb_fixed + 0.5 * max(right_span, 0.1)

            else:
                logtb_free = logtb_fixed - 0.5 * max(left_span, 0.1)

            logtb1, logtb2 = np.sort([logtb_fixed, logtb_free])

        before = logt <= logtb1
        middle = (logt > logtb1) & (logt <= logtb2)
        after = logt > logtb2

        # First slope
        if np.sum(before) >= 2:
            alpha1 = -np.polyfit(logt[before], logf[before], 1)[0]

        else:
            alpha1 = 1.0

        # Middle slope
        if np.sum(middle) >= 2:
            alpha2 = -np.polyfit(logt[middle], logf[middle], 1)[0]

        else:
            alpha2 = alpha1

        # Final slope
        if np.sum(after) >= 2:
            alpha3 = -np.polyfit(logt[after], logf[after], 1)[0]

        else:
            alpha3 = alpha2

        alpha1 = np.clip(alpha1, -5.0, 5.0)
        alpha2 = np.clip(alpha2, -5.0, 5.0)
        alpha3 = np.clip(alpha3, -5.0, 5.0)

        logF0 = np.median(logf + alpha1 * logt)

        if logtb_fixed is not None:
            logtb_free = logtb2 if np.isclose(logtb1, logtb_fixed) else logtb1

            return np.array([logF0, alpha1, alpha2, alpha3, logtb_free])

        return np.array([logF0, alpha1, alpha2, alpha3, logtb1, logtb2])

    else:
        raise ValueError(f"Unknown model: {model}")


# ============================================================
# Model evaluation
# ============================================================


def evaluate_model(logt, params, model):

    if model == "single":
        return single_powerlaw(logt, *params)

    elif model == "broken":
        return broken_powerlaw(logt, *params)

    elif model == "double":
        return double_broken_powerlaw(logt, *params)

    else:
        raise ValueError(f"Unknown model: {model}")


# ============================================================
# Residuals
# ============================================================


def residuals(params, logt, logf, sigma_logf, model, logtb_fixed=None):

    params = expand_params(params, model, logtb_fixed)

    # Explicitly reject invalid double-break ordering
    if model == "double":
        logtb1 = params[4]
        logtb2 = params[5]

        if logtb2 <= logtb1:
            # Return a large penalty rather than allowing an
            # unphysical model.
            return np.ones_like(logf) * 1e6

    model_logf = evaluate_model(logt, params, model)

    return (logf - model_logf) / sigma_logf


# ============================================================
# Parameter bounds
# ============================================================


def parameter_bounds(logt, logf, model, logtb_fixed=None):

    logt_min = np.min(logt)
    logt_max = np.max(logt)

    # Allow a small amount outside the observed time range.
    padding = 0.02 * max(logt_max - logt_min, 1.0)

    lower_tb = logt_min - padding
    upper_tb = logt_max + padding

    # Normalization bounds
    lower_logF = np.min(logf) - 10.0
    upper_logF = np.max(logf) + 10.0

    if model == "single":
        lower = np.array([lower_logF, -10.0])

        upper = np.array([upper_logF, 10.0])

    elif model == "broken":
        if logtb_fixed is None:
            lower = np.array([lower_logF, -10.0, -10.0, lower_tb])

            upper = np.array([upper_logF, 10.0, 10.0, upper_tb])

        else:
            lower = np.array([lower_logF, -10.0, -10.0])

            upper = np.array([upper_logF, 10.0, 10.0])

    elif model == "double":
        if logtb_fixed is None:
            lower = np.array([lower_logF, -10.0, -10.0, -10.0, lower_tb, lower_tb])

            upper = np.array([upper_logF, 10.0, 10.0, 10.0, upper_tb, upper_tb])

        else:
            lower = np.array([lower_logF, -10.0, -10.0, -10.0, lower_tb])

            upper = np.array([upper_logF, 10.0, 10.0, 10.0, upper_tb])

    else:
        raise ValueError(f"Unknown model: {model}")

    return lower, upper


# ============================================================
# Make initial guess feasible
# ============================================================


def make_feasible_initial_guess(p0, lower, upper, model, logtb_fixed=None):

    p0 = np.asarray(p0, dtype=float).copy()

    # --------------------------------------------------------
    # General clipping
    # --------------------------------------------------------

    eps = 1e-8

    p0 = np.maximum(p0, lower + eps)

    p0 = np.minimum(p0, upper - eps)

    # --------------------------------------------------------
    # Explicitly enforce break ordering
    # --------------------------------------------------------

    if model == "double" and logtb_fixed is not None:
        # Keep the free break away from the forced epoch so the
        # middle segment is not degenerate at the start.
        if abs(p0[4] - logtb_fixed) < 1e-4:
            if (logtb_fixed - lower[4]) >= (upper[4] - logtb_fixed):
                p0[4] = logtb_fixed - 0.2 * (logtb_fixed - lower[4])

            else:
                p0[4] = logtb_fixed + 0.2 * (upper[4] - logtb_fixed)

        p0[4] = np.clip(p0[4], lower[4] + eps, upper[4] - eps)

    elif model == "double":
        tb1 = p0[4]
        tb2 = p0[5]

        # If ordering is invalid, reset them to sensible positions.
        if tb2 <= tb1:
            mid = 0.5 * (lower[4] + upper[4])

            span = 0.2 * (upper[4] - lower[4])

            tb1 = mid - span
            tb2 = mid + span

        # Make sure both remain within bounds
        tb1 = np.clip(tb1, lower[4] + eps, upper[4] - eps)

        tb2 = np.clip(tb2, lower[5] + eps, upper[5] - eps)

        # Final ordering check
        if tb2 <= tb1:
            tb1 = lower[4] + 0.3 * (upper[4] - lower[4])

            tb2 = lower[5] + 0.7 * (upper[5] - lower[5])

        p0[4] = tb1
        p0[5] = tb2

    return p0


# ============================================================
# Minimum number of observations
# ============================================================


def minimum_points(model):

    if model == "single":
        return 2

    elif model == "broken":
        return 3

    elif model == "double":
        return 4

    else:
        raise ValueError(f"Unknown model: {model}")


# ============================================================
# Detections in one band
# ============================================================


def band_log_data(df_band, break_epoch=None):
    """
    Positive detections for one band, converted to log10 flux.

    Upper limits are left out. Returns None when the band has no
    detections that can enter a fit.
    """

    detections = df_band[
        ~df_band["UL"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])
    ].copy()

    detections = detections[
        (detections["Times"] > 0)
        & (detections["Fluxes"] > 0)
        & (detections["FluxErrs"] > 0)
    ].copy()

    if len(detections) == 0:
        return None

    t = detections["Times"].values.astype(float)
    f = detections["Fluxes"].values.astype(float)
    ferr = detections["FluxErrs"].values.astype(float)

    idx = np.argsort(t)

    t = t[idx]
    f = f[idx]
    ferr = ferr[idx]

    logt = np.log10(t)
    logf = np.log10(f)

    # sigma(log10 F) = sigma_F / (F ln 10)
    sigma_logf = np.maximum(ferr / (f * LN10), 1e-5)

    logtb_fixed = None if break_epoch is None else np.log10(break_epoch)

    return {
        "t": t,
        "f": f,
        "ferr": ferr,
        "logt": logt,
        "logf": logf,
        "sigma_logf": sigma_logf,
        "n": len(t),
        "logtb_fixed": logtb_fixed,
    }


# ============================================================
# Fit a single band
# ============================================================


def fit_band(df_band, model, break_epoch=None):

    obs = band_log_data(df_band, break_epoch)

    n = 0 if obs is None else obs["n"]

    nmin = minimum_points(model)

    if n < nmin:
        print(f"  Not enough detections for {model}: {n} < {nmin}")

        return None

    t = obs["t"]
    f = obs["f"]
    ferr = obs["ferr"]
    logt = obs["logt"]
    logf = obs["logf"]
    sigma_logf = obs["sigma_logf"]
    logtb_fixed = obs["logtb_fixed"]

    if break_epoch is not None and (break_epoch < t.min() or break_epoch > t.max()):
        print(
            f"  Fixed break at {break_epoch:.3g} s is outside the "
            f"detection range {t.min():.3g}–{t.max():.3g} s"
        )

    # --------------------------------------------------------
    # Initial guess
    # --------------------------------------------------------

    p0 = initial_guess(logt, logf, model, logtb_fixed)

    # --------------------------------------------------------
    # Bounds
    # --------------------------------------------------------

    lower, upper = parameter_bounds(logt, logf, model, logtb_fixed)

    # --------------------------------------------------------
    # IMPORTANT FIX:
    #
    # Ensure x0 lies inside bounds.
    # --------------------------------------------------------

    p0 = make_feasible_initial_guess(p0, lower, upper, model, logtb_fixed)

    # --------------------------------------------------------
    # Fit
    # --------------------------------------------------------

    result = least_squares(
        residuals,
        p0,
        args=(logt, logf, sigma_logf, model, logtb_fixed),
        bounds=(lower, upper),
        max_nfev=10000,
        loss="linear",
    )

    # --------------------------------------------------------
    # Calculate statistics
    # --------------------------------------------------------

    best_free = result.x

    best_params = expand_params(best_free, model, logtb_fixed)

    res = residuals(best_free, logt, logf, sigma_logf, model, logtb_fixed)

    chi2 = np.sum(res**2)

    k = len(best_free)

    dof = n - k

    if dof > 0:
        reduced_chi2 = chi2 / dof
    else:
        reduced_chi2 = np.nan

    bic = chi2 + k * np.log(n)

    # --------------------------------------------------------
    # Covariance estimate
    # --------------------------------------------------------

    covariance = None

    try:
        jac = result.jac

        jtj = jac.T @ jac

        covariance = np.linalg.inv(jtj) * reduced_chi2

        errors_free = np.sqrt(np.diag(covariance))

        errors = _embed_free_errors(errors_free, model, best_params, logtb_fixed)

        covariance = _embed_free_covariance(covariance, model, best_params, logtb_fixed)

    except np.linalg.LinAlgError:
        errors = np.full(len(best_params), np.nan)

    return {
        "params": best_params,
        "errors": errors,
        "covariance": covariance,
        "result": result,
        "t": t,
        "f": f,
        "ferr": ferr,
        "logt": logt,
        "logf": logf,
        "sigma_logf": sigma_logf,
        "residuals": res,
        "chi2": chi2,
        "dof": dof,
        "reduced_chi2": reduced_chi2,
        "bic": bic,
        "n": n,
        "model": model,
        "break_epoch": break_epoch,
        "logtb_fixed": logtb_fixed,
    }


def _free_parameter_indices(model, full_params, logtb_fixed):
    """Positions in the full parameter vector that were optimized."""

    if logtb_fixed is None:
        return np.arange(len(full_params))

    if model == "broken":
        return np.array([0, 1, 2])

    fixed_at = fixed_break_index(full_params, logtb_fixed)

    free = [0, 1, 2, 3, 4 if fixed_at == 5 else 5]

    return np.array(free)


def _embed_free_errors(errors_free, model, full_params, logtb_fixed):

    errors = np.zeros(len(full_params))

    errors[_free_parameter_indices(model, full_params, logtb_fixed)] = errors_free

    return errors


def _embed_free_covariance(covariance_free, model, full_params, logtb_fixed):

    n = len(full_params)

    covariance = np.zeros((n, n))

    idx = _free_parameter_indices(model, full_params, logtb_fixed)

    covariance[np.ix_(idx, idx)] = covariance_free

    return covariance


def expand_shape(shape_free, model, logtb_fixed):
    """Shared temporal parameters, including any fixed break."""

    dummy = np.concatenate([[0.0], np.asarray(shape_free, dtype=float)])

    return expand_params(dummy, model, logtb_fixed)[1:]


def logF0_for_shape(logt, logf, shape, model):
    """Median normalization that places this band on a fixed shape."""

    baseline = evaluate_model(logt, np.concatenate([[0.0], shape]), model)

    return np.median(logf - baseline)


def common_residuals(free, prepared, model, logtb_fixed):

    n_bands = len(prepared)

    shape = expand_shape(free[n_bands:], model, logtb_fixed)

    if model == "double" and shape[4] <= shape[3]:
        n = sum(obs["n"] for _, obs in prepared)

        return np.ones(n) * 1e6

    pieces = []

    for logF0, (_, obs) in zip(free[:n_bands], prepared):
        params = np.concatenate([[logF0], shape])

        model_logf = evaluate_model(obs["logt"], params, model)

        pieces.append((obs["logf"] - model_logf) / obs["sigma_logf"])

    return np.concatenate(pieces)


def _band_fit_record(
    obs,
    params,
    errors,
    residuals_band,
    model,
    break_epoch,
    logtb_fixed,
    common,
    norm_only,
    joint,
):

    chi2_band = float(np.sum(residuals_band**2))

    record = {
        "params": params,
        "errors": errors,
        "t": obs["t"],
        "f": obs["f"],
        "ferr": obs["ferr"],
        "logt": obs["logt"],
        "logf": obs["logf"],
        "sigma_logf": obs["sigma_logf"],
        "residuals": residuals_band,
        "chi2": chi2_band,
        "n": obs["n"],
        "model": model,
        "break_epoch": break_epoch,
        "logtb_fixed": logtb_fixed,
        "common": common,
        "norm_only": norm_only,
    }

    if joint is not None and not norm_only:
        record["dof"] = joint["dof"]
        record["reduced_chi2"] = joint["reduced_chi2"]
        record["bic"] = joint["bic"]
        record["joint_chi2"] = joint["chi2"]
        record["joint_n"] = joint["n"]
        record["joint_k"] = joint["k"]

    else:
        k = 1
        dof = obs["n"] - k

        record["dof"] = dof
        record["reduced_chi2"] = chi2_band / dof if dof > 0 else np.nan
        record["bic"] = chi2_band + k * np.log(obs["n"])

    return record


def fit_normalization(obs, shape, model, break_epoch, logtb_fixed):
    """
    Place one band on a power law whose temporal shape is already fixed.
    """

    baseline = evaluate_model(obs["logt"], np.concatenate([[0.0], shape]), model)

    weight = 1.0 / obs["sigma_logf"] ** 2

    logF0 = float(np.sum(weight * (obs["logf"] - baseline)) / np.sum(weight))

    residuals_band = (obs["logf"] - baseline - logF0) / obs["sigma_logf"]

    chi2 = float(np.sum(residuals_band**2))

    dof = obs["n"] - 1

    scale = chi2 / dof if dof > 0 else 1.0

    err_logF0 = np.sqrt(scale / np.sum(weight))

    params = np.concatenate([[logF0], shape])

    errors = np.zeros(len(params))

    errors[0] = err_logF0

    return _band_fit_record(
        obs,
        params,
        errors,
        residuals_band,
        model,
        break_epoch,
        logtb_fixed,
        common=True,
        norm_only=True,
        joint=None,
    )


def fit_common(data, fit_bands, plot_bands, model, break_epoch=None):
    """
    One temporal power law for several bands.

    Temporal indices and break times are shared. Each band keeps its
    own logF0, because the bands do not have the same flux scale.

    Bands in plot_bands that did not enter the fit are drawn with that
    same shape; only their normalization is adjusted.
    """

    prepared = []
    no_detections = set()

    for band in fit_bands:
        df_band = data[data["Filt"].astype(str) == band]

        obs = band_log_data(df_band, break_epoch)

        if obs is None:
            print(f"  {band}: no detections, left out of the fit")

            no_detections.add(band)

            continue

        prepared.append((band, obs))

    n_total = sum(obs["n"] for _, obs in prepared)

    nmin = minimum_points(model)

    if n_total < nmin or len(prepared) == 0:
        print(f"  Not enough detections for a common {model} fit: {n_total} < {nmin}")

        return {}

    logtb_fixed = prepared[0][1]["logtb_fixed"]

    t_all = np.concatenate([obs["t"] for _, obs in prepared])

    if break_epoch is not None and (
        break_epoch < t_all.min() or break_epoch > t_all.max()
    ):
        print(
            f"  Fixed break at {break_epoch:.3g} s is outside the "
            f"detection range {t_all.min():.3g}–{t_all.max():.3g} s"
        )

    _, richest = max(prepared, key=lambda item: item[1]["n"])

    shape_free0 = initial_guess(richest["logt"], richest["logf"], model, logtb_fixed)[
        1:
    ]

    shape0 = expand_shape(shape_free0, model, logtb_fixed)

    logF0s = np.array(
        [
            logF0_for_shape(obs["logt"], obs["logf"], shape0, model)
            for _, obs in prepared
        ]
    )

    logt_all = np.concatenate([obs["logt"] for _, obs in prepared])
    logf_all = np.concatenate([obs["logf"] for _, obs in prepared])

    lower_shape, upper_shape = parameter_bounds(logt_all, logf_all, model, logtb_fixed)

    lower_logF = []
    upper_logF = []

    for _, obs in prepared:
        lower_b, upper_b = parameter_bounds(
            obs["logt"], obs["logf"], model, logtb_fixed
        )

        lower_logF.append(lower_b[0])
        upper_logF.append(upper_b[0])

    lower = np.concatenate([lower_logF, lower_shape[1:]])
    upper = np.concatenate([upper_logF, upper_shape[1:]])

    dummy = np.concatenate([[0.0], shape_free0])

    dummy_lower = np.concatenate([[-100.0], lower_shape[1:]])
    dummy_upper = np.concatenate([[100.0], upper_shape[1:]])

    dummy = make_feasible_initial_guess(
        dummy, dummy_lower, dummy_upper, model, logtb_fixed
    )

    shape_free0 = dummy[1:]

    eps = 1e-8

    logF0s = np.clip(
        logF0s,
        lower[: len(logF0s)] + eps,
        upper[: len(logF0s)] - eps,
    )

    p0 = np.concatenate([logF0s, shape_free0])

    result = least_squares(
        common_residuals,
        p0,
        args=(prepared, model, logtb_fixed),
        bounds=(lower, upper),
        max_nfev=10000,
        loss="linear",
    )

    if not result.success:
        print(f"  Fit did not converge: {result.message}")

    best_free = result.x

    shape = expand_shape(best_free[len(prepared) :], model, logtb_fixed)

    res = common_residuals(best_free, prepared, model, logtb_fixed)

    chi2 = float(np.sum(res**2))

    k = len(best_free)

    dof = n_total - k

    reduced_chi2 = chi2 / dof if dof > 0 else np.nan

    bic = chi2 + k * np.log(n_total)

    try:
        # The break is a kink, so one Jacobian direction is numerical
        # noise. A pseudoinverse drops that direction and keeps finite
        # errors on the parameters the data actually constrain.
        covariance = np.linalg.pinv(result.jac.T @ result.jac, rcond=1e-10)

        if np.isfinite(reduced_chi2):
            covariance = covariance * reduced_chi2

        diag = np.diag(covariance)

        errors_free = np.sqrt(np.clip(diag, 0.0, None))

        errors_free[~np.isfinite(diag) | (diag < 0)] = np.nan

    except np.linalg.LinAlgError:
        errors_free = np.full(len(best_free), np.nan)

    if np.any(result.active_mask != 0):
        print("  A parameter finished on its bound.")

    joint = {
        "chi2": chi2,
        "dof": dof,
        "reduced_chi2": reduced_chi2,
        "bic": bic,
        "n": n_total,
        "k": k,
    }

    fits = {}

    offset = 0

    for i, (band, obs) in enumerate(prepared):
        residuals_band = res[offset : offset + obs["n"]]

        offset += obs["n"]

        params = np.concatenate([[best_free[i]], shape])

        errors_band_free = np.concatenate(
            [[errors_free[i]], errors_free[len(prepared) :]]
        )

        errors = _embed_free_errors(errors_band_free, model, params, logtb_fixed)

        fits[band] = _band_fit_record(
            obs,
            params,
            errors,
            residuals_band,
            model,
            break_epoch,
            logtb_fixed,
            common=True,
            norm_only=False,
            joint=joint,
        )

    fitted = set(fits)

    for band in plot_bands:
        if band in fitted or band in no_detections:
            continue

        df_band = data[data["Filt"].astype(str) == band]

        obs = band_log_data(df_band, break_epoch)

        if obs is None:
            print(f"  {band}: no detections, data only")

            continue

        fits[band] = fit_normalization(obs, shape, model, break_epoch, logtb_fixed)

        print(f"  {band}: normalization only (not used in the fit)")

    return fits


# ============================================================
# Print fit result
# ============================================================


def print_fit_result(band, fit):

    if fit is None:
        return

    p = fit["params"]
    e = fit["errors"]

    print()
    print("=" * 70)
    print(f"Band: {band}")
    print("=" * 70)

    print(
        f"N = {fit['n']}, "
        f"dof = {fit['dof']}, "
        f"reduced chi2 = {fit['reduced_chi2']:.3f}, "
        f"BIC = {fit['bic']:.3f}"
    )

    if fit["model"] == "single":
        print(f"logF0 = {p[0]:.5f} +/- {e[0]:.5f}")

        print(f"alpha = {p[1]:.5f} +/- {e[1]:.5f}")

    elif fit["model"] == "broken":
        print(f"logF0 = {p[0]:.5f} +/- {e[0]:.5f}")

        print(f"alpha1 = {p[1]:.5f} +/- {e[1]:.5f}")

        print(f"alpha2 = {p[2]:.5f} +/- {e[2]:.5f}")

        tb_fixed = fit.get("logtb_fixed") is not None

        print(f"log10(tb/s) = {_format_value(p[3], e[3], tb_fixed)}")

        print(f"tb = {10 ** p[3]:.3g} s")

    elif fit["model"] == "double":
        print(f"logF0 = {p[0]:.5f} +/- {e[0]:.5f}")

        print(f"alpha1 = {p[1]:.5f} +/- {e[1]:.5f}")

        print(f"alpha2 = {p[2]:.5f} +/- {e[2]:.5f}")

        print(f"alpha3 = {p[3]:.5f} +/- {e[3]:.5f}")

        fixed_at = None

        if fit.get("logtb_fixed") is not None:
            fixed_at = fixed_break_index(p, fit["logtb_fixed"])

        print(f"log10(tb1/s) = {_format_value(p[4], e[4], fixed_at == 4)}")

        print(f"log10(tb2/s) = {_format_value(p[5], e[5], fixed_at == 5)}")

        print(f"tb1 = {10 ** p[4]:.3g} s")

        print(f"tb2 = {10 ** p[5]:.3g} s")


def _format_value(value, error, fixed):

    if fixed:
        return f"{value:.5f} (fixed)"

    return f"{value:.5f} +/- {error:.5f}"


def print_common_result(fits, fit_bands):
    """Shared temporal parameters, then one normalization per band."""

    fitted = [
        band for band in fit_bands if band in fits and not fits[band].get("norm_only")
    ]

    if not fitted:
        return

    proto = fits[fitted[0]]

    p = proto["params"]
    e = proto["errors"]

    print()
    print("=" * 70)
    print("Common power law: " + ", ".join(fitted))
    print("=" * 70)

    print(
        f"N = {proto['joint_n']}, "
        f"k = {proto['joint_k']}, "
        f"dof = {proto['dof']}, "
        f"chi2 = {proto['joint_chi2']:.3f}, "
        f"reduced chi2 = {proto['reduced_chi2']:.3f}, "
        f"BIC = {proto['bic']:.3f}"
    )

    if proto["model"] == "single":
        print(f"alpha = {p[1]:.5f} +/- {e[1]:.5f}")

    elif proto["model"] == "broken":
        print(f"alpha1 = {p[1]:.5f} +/- {e[1]:.5f}")

        print(f"alpha2 = {p[2]:.5f} +/- {e[2]:.5f}")

        tb_fixed = proto.get("logtb_fixed") is not None

        print(f"log10(tb/s) = {_format_value(p[3], e[3], tb_fixed)}")

        print(f"tb = {10 ** p[3]:.3g} s")

    elif proto["model"] == "double":
        print(f"alpha1 = {p[1]:.5f} +/- {e[1]:.5f}")

        print(f"alpha2 = {p[2]:.5f} +/- {e[2]:.5f}")

        print(f"alpha3 = {p[3]:.5f} +/- {e[3]:.5f}")

        fixed_at = None

        if proto.get("logtb_fixed") is not None:
            fixed_at = fixed_break_index(p, proto["logtb_fixed"])

        print(f"log10(tb1/s) = {_format_value(p[4], e[4], fixed_at == 4)}")

        print(f"log10(tb2/s) = {_format_value(p[5], e[5], fixed_at == 5)}")

        print(f"tb1 = {10 ** p[4]:.3g} s")

        print(f"tb2 = {10 ** p[5]:.3g} s")

    print()
    print("Normalizations")

    for band in fitted:
        fit = fits[band]

        print(
            f"  {band}: logF0 = {fit['params'][0]:.5f} +/- {fit['errors'][0]:.5f}"
            f"    N = {fit['n']}, chi2 = {fit['chi2']:.3f}"
        )

    norm_only = [
        band
        for band, fit in fits.items()
        if fit.get("norm_only") and band not in fitted
    ]

    if norm_only:
        print()
        print("Normalization only (shape fixed from the bands above)")

        for band in norm_only:
            fit = fits[band]

            print(
                f"  {band}: logF0 = {fit['params'][0]:.5f} +/- {fit['errors'][0]:.5f}"
                f"    N = {fit['n']}, chi2 = {fit['chi2']:.3f}"
            )


# ============================================================
# Plot
# ============================================================


def powerlaw_sections(tmin, tmax, params, model):
    """
    Time intervals and temporal index for each power-law segment.

    Returns (t_left, t_right, alpha), clipped to the plotted time range.
    """

    if model == "single":
        breaks = []
        alphas = [params[1]]

    elif model == "broken":
        breaks = [10 ** params[3]]
        alphas = [params[1], params[2]]

    elif model == "double":
        breaks = [10 ** params[4], 10 ** params[5]]
        alphas = [params[1], params[2], params[3]]

    else:
        return []

    edges = [tmin, *breaks, tmax]
    sections = []

    for left, right, alpha in zip(edges[:-1], edges[1:], alphas):
        left = max(float(left), tmin)
        right = min(float(right), tmax)

        if right > left:
            sections.append((left, right, float(alpha)))

    return sections


def label_powerlaw_slopes(
    ax,
    tmin,
    tmax,
    params,
    model,
    color,
    flux_range=None,
    scale=1.0,
    reduced_chi2=None,
):
    """Write the fitted temporal index at the middle of each segment.

    When reduced_chi2 is given, it is written once, on the first
    segment that receives a label.
    """

    sections = powerlaw_sections(tmin, tmax, params, model)
    span = np.log10(tmax) - np.log10(tmin)
    chi2_pending = reduced_chi2 is not None and np.isfinite(reduced_chi2)

    for t_left, t_right, alpha in sections:
        segment = np.log10(t_right) - np.log10(t_left)

        # A single power law fills the panel even when the data span is
        # short. Only drop a piece of a broken power law that is too
        # narrow to read next to its neighbours.
        if len(sections) > 1 and span > 0 and segment / span < 0.12:
            continue

        t_mid = np.sqrt(t_left * t_right)
        f_mid = scale * 10 ** evaluate_model(np.log10([t_mid]), params, model)[0]

        # Keep the label on the part of the curve that is inside the axes.
        if flux_range is not None and not (flux_range[0] < f_mid < flux_range[1]):
            samples = np.logspace(np.log10(t_left), np.log10(t_right), 40)
            fluxes = scale * 10 ** evaluate_model(np.log10(samples), params, model)
            inside = (fluxes > flux_range[0]) & (fluxes < flux_range[1])

            if not np.any(inside):
                continue

            nearest = np.argmin(np.abs(np.log10(samples[inside]) - np.log10(t_mid)))
            t_mid = samples[inside][nearest]
            f_mid = fluxes[inside][nearest]

        text = rf"$\alpha={alpha:.2f}$"

        if chi2_pending:
            text += "\n" + rf"$\chi^2_\nu={reduced_chi2:.2f}$"
            chi2_pending = False

        ax.annotate(
            text,
            xy=(t_mid, f_mid),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=color,
            fontsize=11,
            annotation_clip=False,
            clip_on=False,
            zorder=5,
        )


def mark_break(ax, axres, tb):
    """Draw a break and label it with the epoch in seconds."""

    ax.axvline(tb, linestyle=":", linewidth=1.5)

    axres.axvline(tb, linestyle=":", linewidth=1.5)

    ax.text(
        tb,
        0.98,
        f"{tb:.3g} s",
        transform=ax.get_xaxis_transform(),
        rotation=90,
        ha="right",
        va="top",
        fontsize=9,
        clip_on=False,
        zorder=6,
    )


def _is_upper_limit(series):

    return series.astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])


def _band_multiplier(band):
    """Flux multiplier from lc_plot_settings_default. Unmapped bands use 1."""

    return float(lc_plot_settings_default["multipliers"].get(band, 1.0))


def _band_colors(bands):
    """
    Color for each filter from lc_plot_settings_default.

    A band with no entry gets a color that stays the same for that name.
    """

    defined = lc_plot_settings_default["band_colors"]
    colors = {}

    for band in bands:
        if band in defined:
            colors[band] = defined[band]

        else:
            rng = random.Random(str(band))
            colors[band] = "#{:06x}".format(rng.randint(0, 0xFFFFFF))

    return colors


def plot_common_results(data, fits, model, bands, output=None):
    """
    All bands on one light curve, with one residual panel underneath.

    A band that entered the fit is a solid curve. A band whose
    normalization was set afterwards is dashed.
    """

    fig, (ax, axres) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(5, 3.5),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.0},
    )

    plotted = data[data["Filt"].astype(str).isin(bands)]
    times = plotted.loc[plotted["Times"] > 0, "Times"]
    t_lo = float(times.min())
    t_hi = float(times.max())

    fluxes = plotted.loc[
        (plotted["Times"] > 0) & (plotted["Fluxes"] > 0),
        "Fluxes",
    ]
    f_lo = float(fluxes.min())
    f_hi = float(fluxes.max())

    colors = _band_colors(bands)
    legend_handles = []
    residual_sets = []
    reference = None

    tmodel = np.logspace(np.log10(t_lo), np.log10(t_hi), 500)
    logtmodel = np.log10(tmodel)

    for band in bands:
        color = colors[band]
        df_band = data[data["Filt"].astype(str) == band]
        fit = fits.get(band)

        detections = df_band[
            ~_is_upper_limit(df_band["UL"])
            & (df_band["Times"] > 0)
            & (df_band["Fluxes"] > 0)
        ]

        upper = df_band[
            _is_upper_limit(df_band["UL"])
            & (df_band["Times"] > 0)
            & (df_band["Fluxes"] > 0)
        ]

        if len(detections) > 0:
            ax.errorbar(
                detections["Times"],
                detections["Fluxes"],
                yerr=detections["FluxErrs"],
                fmt="o",
                color=color,
                ecolor=color,
                capsize=2,
                markersize=5,
                linestyle="none",
                zorder=3,
            )

        if len(upper) > 0:
            ax.errorbar(
                upper["Times"],
                upper["Fluxes"],
                yerr=0.15 * upper["Fluxes"],
                uplims=True,
                fmt="v",
                color=color,
                ecolor=color,
                markersize=6,
                linestyle="none",
                zorder=3,
            )

        linestyle = "none"
        label = band

        if fit is not None:
            fmodel = 10 ** evaluate_model(logtmodel, fit["params"], model)

            if fit.get("norm_only"):
                linestyle = "--"
                label = f"{band} (norm.)"

            else:
                linestyle = "-"

            ax.plot(
                tmodel,
                fmodel,
                linestyle=linestyle,
                color=color,
                linewidth=1.8,
                zorder=2,
            )

            axres.errorbar(
                fit["t"],
                fit["residuals"],
                fmt="o",
                color=color,
                markersize=4,
                linestyle="none",
                zorder=3,
            )

            residual_sets.append(fit["residuals"])

            span = np.log10(fit["t"].max()) - np.log10(fit["t"].min())
            rank = (0 if fit.get("norm_only") else 1, span)

            if reference is None or rank > reference[0]:
                reference = (rank, fit)

        elif len(upper) > 0 and len(detections) == 0:
            label = f"{band} (limit)"
            linestyle = "none"

        elif len(detections) == 0 and len(upper) == 0:
            continue

        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                marker="v" if label.endswith("(limit)") else "o",
                linestyle=linestyle,
                markersize=5,
                label=label,
            )
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    axres.set_xscale("log")

    ax.set_xlim(t_lo, t_hi)

    if np.isclose(f_lo, f_hi):
        ax.set_ylim(f_lo / 3.0, f_hi * 3.0)

    else:
        pad = 0.12 * (np.log10(f_hi) - np.log10(f_lo))

        ax.set_ylim(
            10 ** (np.log10(f_lo) - pad),
            10 ** (np.log10(f_hi) + pad),
        )

    ax.set_ylabel("Flux density (mJy)")
    ax.grid(True, which="both", alpha=0.3)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    n_legend = len(legend_handles)

    if n_legend:
        n_cols = min(n_legend, 4)
        n_rows = (n_legend + n_cols - 1) // n_cols
        # Room under the residual xlabel for the legend, plus the label itself.
        legend_in = 0.24 * n_rows + 0.04
        fig_h = 3.5 + legend_in
        fig.set_size_inches(5, fig_h)
        fig.subplots_adjust(bottom=(0.50 + legend_in) / fig_h)

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=n_cols,
            fontsize=8,
            frameon=True,
            borderaxespad=0,
        )

    axres.axhline(0, color="0.4", linestyle="--", linewidth=1, zorder=1)
    axres.set_ylabel(r"Residual ($\sigma$)")
    axres.set_xlabel("Time since trigger (s)")
    axres.grid(True, which="both", alpha=0.3)

    if residual_sets:
        residual_sigma = np.concatenate(residual_sets)

        axres.set_ylim(
            min(-4, np.min(residual_sigma) - 1),
            max(4, np.max(residual_sigma) + 1),
        )

    else:
        axres.set_ylim(-4, 4)

    if reference is not None:
        fit = reference[1]

        label_powerlaw_slopes(
            ax,
            t_lo,
            t_hi,
            fit["params"],
            model,
            "black",
            flux_range=ax.get_ylim(),
        )

        text = (
            rf"joint $\chi^2_\nu={fit['reduced_chi2']:.2f}$"
            "\n"
            rf"BIC = {fit['bic']:.1f}"
        )

        if fit.get("norm_only"):
            text = (
                "normalization only"
                "\n"
                rf"$\chi^2={fit['chi2']:.2f}$"
            )

        ax.text(
            0.03,
            0.05,
            text,
            transform=ax.transAxes,
            verticalalignment="bottom",
            bbox=dict(boxstyle="round", alpha=0.8),
            zorder=6,
        )

        p = fit["params"]

        if model == "broken":
            mark_break(ax, axres, 10 ** p[3])

        elif model == "double":
            mark_break(ax, axres, 10 ** p[4])
            mark_break(ax, axres, 10 ** p[5])

    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight", format="pdf")

        print(f"\nSaved figure to: {output}")

    else:
        plt.show()

    plt.close(fig)


def plot_results(data, fits, model, bands, output=None):

    # --------------------------------------------------------
    # Figure
    #
    # Each band is a light-curve panel with its residual panel
    # attached underneath (no gap). Bands are separated from
    # each other.
    # --------------------------------------------------------

    fig = plt.figure(figsize=(5, 1.9 * len(bands)))

    outer = fig.add_gridspec(
        len(bands),
        1,
        left=0.10,
        right=0.97,
        top=0.97,
        bottom=0.07,
        hspace=0.32,
    )

    # --------------------------------------------------------
    # Shared time range
    # --------------------------------------------------------

    plotted = data[data["Filt"].astype(str).isin(bands)]
    times = plotted.loc[plotted["Times"] > 0, "Times"]
    t_lo = float(times.min())
    t_hi = float(times.max())

    # --------------------------------------------------------
    # Shared flux range
    # --------------------------------------------------------

    fluxes = plotted.loc[
        (plotted["Times"] > 0) & (plotted["Fluxes"] > 0),
        "Fluxes",
    ]
    f_lo = float(fluxes.min())
    f_hi = float(fluxes.max())

    # --------------------------------------------------------
    # Plot each band
    # --------------------------------------------------------

    for i, band in enumerate(bands):
        inner = outer[i].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.0)

        ax = fig.add_subplot(inner[0])
        axres = fig.add_subplot(inner[1], sharex=ax)

        ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        df_band = data[data["Filt"].astype(str) == band].copy()

        # ----------------------------------------------------
        # Detections
        # ----------------------------------------------------

        detections = df_band[
            ~df_band["UL"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])
        ].copy()

        detections = detections[(detections["Times"] > 0) & (detections["Fluxes"] > 0)]

        if len(detections) > 0:
            ax.errorbar(
                detections["Times"],
                detections["Fluxes"],
                yerr=detections["FluxErrs"],
                fmt="o",
                capsize=3,
                label=f"{band} detections",
            )

        # ----------------------------------------------------
        # Upper limits
        # ----------------------------------------------------

        upper = df_band[
            df_band["UL"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])
        ].copy()

        upper = upper[(upper["Times"] > 0) & (upper["Fluxes"] > 0)]

        if len(upper) > 0:
            ax.errorbar(
                upper["Times"],
                upper["Fluxes"],
                yerr=0.15 * upper["Fluxes"],
                uplims=True,
                fmt="v",
                markersize=6,
                label=f"{band} upper limits",
            )

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        fit = fits.get(band)

        if fit is not None:
            tmin = np.min(df_band["Times"][df_band["Times"] > 0])

            tmax = np.max(df_band["Times"][df_band["Times"] > 0])

            tmodel = np.logspace(np.log10(tmin), np.log10(tmax), 500)

            logtmodel = np.log10(tmodel)

            logfmodel = evaluate_model(logtmodel, fit["params"], model)

            fmodel = 10**logfmodel

            (fit_line,) = ax.plot(
                tmodel, fmodel, "-", linewidth=2, label=f"{model} fit"
            )

            fit_color = fit_line.get_color()

            # ------------------------------------------------
            # Residuals
            # ------------------------------------------------

            tres = fit["t"]

            residuals_sigma = fit["residuals"]

            axres.axhline(0, linestyle="--", linewidth=1)

            axres.errorbar(tres, residuals_sigma, fmt="o")

            axres.set_ylabel(r"Residual ($\sigma$)")

            axres.set_ylim(
                min(-4, np.min(residuals_sigma) - 1),
                max(4, np.max(residuals_sigma) + 1),
            )

        # ----------------------------------------------------
        # Main plot formatting
        # ----------------------------------------------------

        ax.set_xscale("log")
        ax.set_yscale("log")

        if fit is not None:
            label_powerlaw_slopes(ax, tmin, tmax, fit["params"], model, fit_color)

        ax.set_ylabel("Flux density (mJy)")

        ax.legend(loc="best")

        ax.grid(True, which="both", alpha=0.3)

        axres.set_xscale("log")

        axres.grid(True, which="both", alpha=0.3)

        # ----------------------------------------------------
        # Statistics in plot
        # ----------------------------------------------------

        if fit is not None:
            text = (
                rf"$\chi^2_\nu={fit['reduced_chi2']:.2f}$"
                "\n"
                rf"BIC = {fit['bic']:.1f}"
            )

            ax.text(
                0.03,
                0.05,
                text,
                transform=ax.transAxes,
                verticalalignment="bottom",
                bbox=dict(boxstyle="round", alpha=0.8),
            )

        # ----------------------------------------------------
        # Break lines
        # ----------------------------------------------------

        if fit is not None:
            p = fit["params"]

            if model == "broken":
                mark_break(ax, axres, 10 ** p[3])

            elif model == "double":
                mark_break(ax, axres, 10 ** p[4])
                mark_break(ax, axres, 10 ** p[5])

        # ----------------------------------------------------
        # X label and shared limits
        # ----------------------------------------------------

        axres.set_xlabel("Time since trigger (s)")

        if len(bands) > 1:
            ax.set_xlim(t_lo, t_hi)
            ax.set_ylim(f_lo, f_hi)

    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight", format="pdf")

        print(f"\nSaved figure to: {output}")

    else:
        plt.show()


def _model_breaks(params, model):
    """Observer-frame break times (seconds) for a fitted model."""

    if model == "broken":
        return [10 ** params[3]]

    if model == "double":
        return [10 ** params[4], 10 ** params[5]]

    return []


def plot_all_fitted_bands(data, fits, model, bands, output=None):
    """
    Every band on one light curve.

    Fluxes are multiplied by the lc_plot_settings_default factor for
    that band. Detections, upper limits, and the fitted model share the
    axes. Each fitted segment is labeled with its temporal index, and
    each band is labeled with its reduced chi-squared.
    """

    plotted = data[data["Filt"].astype(str).isin(bands)]
    times = plotted.loc[plotted["Times"] > 0, "Times"]

    if len(times) == 0:
        print("\nNo positive fluxes to draw on the combined light curve.")
        return

    t_lo = float(times.min())
    t_hi = float(times.max())

    fig, ax = plt.subplots(figsize=(5, 3))
    colors = _band_colors(bands)
    legend_handles = []
    slope_labels = []
    scaled_fluxes = []

    for band in bands:
        color = colors[band]
        multiplier = _band_multiplier(band)
        df_band = data[data["Filt"].astype(str) == band]
        fit = fits.get(band)

        detections = df_band[
            ~_is_upper_limit(df_band["UL"])
            & (df_band["Times"] > 0)
            & (df_band["Fluxes"] > 0)
        ]

        upper = df_band[
            _is_upper_limit(df_band["UL"])
            & (df_band["Times"] > 0)
            & (df_band["Fluxes"] > 0)
        ]

        if len(detections) > 0:
            scaled_fluxes.append(
                detections["Fluxes"].to_numpy(dtype=float) * multiplier
            )

            ax.errorbar(
                detections["Times"],
                detections["Fluxes"] * multiplier,
                yerr=detections["FluxErrs"] * multiplier,
                fmt="o",
                color=color,
                ecolor=color,
                mec="black",
                capsize=2,
                markersize=5,
                elinewidth=0.6,
                linestyle="none",
                zorder=3,
            )

        if len(upper) > 0:
            scaled_fluxes.append(upper["Fluxes"].to_numpy(dtype=float) * multiplier)

            ax.errorbar(
                upper["Times"],
                upper["Fluxes"] * multiplier,
                yerr=0.15 * upper["Fluxes"] * multiplier,
                uplims=True,
                fmt="v",
                color=color,
                ecolor=color,
                mec="black",
                markersize=6,
                linestyle="none",
                zorder=3,
            )

        drew_model = False

        if fit is not None:
            band_times = df_band.loc[df_band["Times"] > 0, "Times"]

            if len(band_times) > 0:
                tmin = float(band_times.min())
                tmax = float(band_times.max())

                if np.isclose(tmin, tmax):
                    tmodel = np.array([tmin])

                else:
                    tmodel = np.logspace(np.log10(tmin), np.log10(tmax), 500)

                fmodel = multiplier * 10 ** evaluate_model(
                    np.log10(tmodel), fit["params"], model
                )

                ax.plot(
                    tmodel,
                    fmodel,
                    linestyle="-",
                    color=color,
                    linewidth=1.8,
                    zorder=2,
                )

                drew_model = True
                slope_labels.append(
                    (
                        tmin,
                        tmax,
                        fit["params"],
                        color,
                        multiplier,
                        fit["reduced_chi2"],
                    )
                )

                for tb in _model_breaks(fit["params"], model):
                    if t_lo <= tb <= t_hi:
                        ax.axvline(
                            tb,
                            color=color,
                            linestyle=":",
                            linewidth=1.0,
                            alpha=0.7,
                            zorder=1,
                        )

        if len(detections) == 0 and len(upper) == 0 and not drew_model:
            continue

        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                marker="v" if len(detections) == 0 and len(upper) > 0 else "o",
                linestyle="-" if drew_model else "none",
                markeredgecolor="black",
                markersize=5,
                label=f"{band} x {multiplier:g}",
            )
        )

    if not scaled_fluxes:
        plt.close(fig)
        print("\nNo positive fluxes to draw on the combined light curve.")
        return

    scaled = np.concatenate(scaled_fluxes)
    f_lo = float(np.min(scaled))
    f_hi = float(np.max(scaled))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(t_lo, t_hi)

    if np.isclose(f_lo, f_hi):
        ax.set_ylim(f_lo / 3.0, f_hi * 3.0)

    else:
        pad = 0.12 * (np.log10(f_hi) - np.log10(f_lo))

        ax.set_ylim(
            10 ** (np.log10(f_lo) - pad),
            10 ** (np.log10(f_hi) + pad),
        )

    for tmin, tmax, params, color, scale, reduced_chi2 in slope_labels:
        label_powerlaw_slopes(
            ax,
            tmin,
            tmax,
            params,
            model,
            color,
            flux_range=ax.get_ylim(),
            scale=scale,
            reduced_chi2=reduced_chi2,
        )

    ax.set_xlabel("Time since trigger (s)")
    ax.set_ylabel("Flux density (mJy)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0,
        fontsize=8,
        frameon=True,
    )

    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight", format="pdf")

        print(f"\nSaved combined figure to: {output}")

    else:
        plt.show()

    plt.close(fig)


# ============================================================
# Spectrum from the light-curve fit
# ============================================================


def band_frequency(data, band):
    """Median observing frequency (Hz) of one filter. None if unknown."""

    nu = pd.to_numeric(
        data.loc[data["Filt"].astype(str) == band, "Freqs"],
        errors="coerce",
    )

    nu = nu[np.isfinite(nu) & (nu > 0)]

    if len(nu) == 0:
        return None

    return float(np.median(nu))


def _measured_at_epochs(data, band, nu, epochs):
    """
    Detections of a band that was not fit, snapped to the nearest epoch.

    One row per epoch. Several detections on the same epoch are averaged
    in log flux. Empty when the band has no positive detections.
    """

    df_band = data[data["Filt"].astype(str) == band]

    detections = df_band[
        ~_is_upper_limit(df_band["UL"])
        & (df_band["Times"] > 0)
        & (df_band["Fluxes"] > 0)
    ]

    if len(detections) == 0:
        return []

    epochs = np.asarray(epochs, dtype=float)
    log_epochs = np.log10(epochs)
    grouped = {}

    for row in detections.itertuples(index=False):
        epoch = float(epochs[int(np.argmin(np.abs(log_epochs - np.log10(row.Times))))])

        grouped.setdefault(epoch, []).append(float(row.Fluxes))

    rows = []

    for epoch in sorted(grouped):
        flux = float(np.exp(np.mean(np.log(grouped[epoch]))))

        rows.append(
            {
                "epoch_s": epoch,
                "band": band,
                "frequency_Hz": nu,
                "flux_mJy": flux,
                "extrapolated": False,
                "measured": True,
            }
        )

    return rows


def spectrum_from_fit(data, fits, epochs=None):
    """
    Flux density at each band, at fixed observer times.

    Fitted bands are evaluated from the light-curve model. A band that
    has a frequency but too few detections for that fit is still
    included: each detection is placed on the nearest epoch and marked
    measured. Epochs outside the time span of the fitted detections are
    marked extrapolated.

    Returns a table with epoch_s, band, frequency_Hz, flux_mJy,
    extrapolated, measured. None when nothing can be evaluated.
    """

    if epochs is None:
        epochs = SPECTRUM_EPOCHS_S

    epochs = np.asarray(epochs, dtype=float)

    usable = []

    for band, fit in fits.items():
        if not fit:
            continue

        nu = band_frequency(data, band)

        if nu is None:
            print(f"  {band}: no frequency, left out of the spectrum")

            continue

        usable.append((band, nu, fit))

    rows = []

    if usable:
        t_fit = np.concatenate([fit["t"] for _, _, fit in usable])
        t_lo = float(t_fit.min())
        t_hi = float(t_fit.max())

        for epoch in epochs:
            extrapolated = bool(epoch < t_lo or epoch > t_hi)
            logt = np.log10(epoch)

            for band, nu, fit in usable:
                logf = evaluate_model(np.array([logt]), fit["params"], fit["model"])[0]

                rows.append(
                    {
                        "epoch_s": float(epoch),
                        "band": band,
                        "frequency_Hz": nu,
                        "flux_mJy": float(10**logf),
                        "extrapolated": extrapolated,
                        "measured": False,
                    }
                )

    fitted_bands = {band for band, _, _ in usable}

    for band, fit in fits.items():
        if band in fitted_bands or fit:
            continue

        nu = band_frequency(data, band)

        if nu is None:
            print(f"  {band}: no frequency, left out of the spectrum")

            continue

        measured = _measured_at_epochs(data, band, nu, epochs)

        if not measured:
            print(f"  {band}: no detections, left out of the spectrum")

            continue

        placed = ", ".join(f"{row['epoch_s']:.3g} s" for row in measured)

        print(f"  {band}: measured flux placed at {placed}")

        rows.extend(measured)

    if not rows:
        return None

    spectrum = pd.DataFrame(rows)

    spectrum = spectrum.sort_values(
        ["epoch_s", "frequency_Hz", "band"], kind="mergesort"
    )

    return spectrum.reset_index(drop=True)


def _spectrum_regimes(frequency):
    """radio, optical, or xray for each frequency."""

    frequency = np.asarray(frequency, dtype=float)
    regime = np.full(frequency.shape, "optical", dtype=object)

    regime[frequency < SPECTRUM_RADIO_HZ] = "radio"
    regime[frequency > SPECTRUM_XRAY_HZ] = "xray"

    return regime


def fit_spectrum_powerlaw(frequency, flux):
    """
    Single power law F_ν ∝ ν^{-β}.

    Returns (beta, log10 of the flux at 1 Hz). None when fewer than
    two distinct frequencies are available.
    """

    frequency = np.asarray(frequency, dtype=float)
    flux = np.asarray(flux, dtype=float)

    good = np.isfinite(frequency) & np.isfinite(flux) & (frequency > 0) & (flux > 0)

    frequency = frequency[good]
    flux = flux[good]

    if len(frequency) < 2:
        return None

    log_nu = np.log10(frequency)

    if np.ptp(log_nu) <= 0:
        return None

    # log10 F = log10 F(1 Hz) - β log10 ν
    slope, log_f_1hz = np.polyfit(log_nu, np.log10(flux), 1)

    return -float(slope), float(log_f_1hz)


def _spectrum_leg(frequency, flux, name):
    """One power-law leg drawn across the frequencies that were fit."""

    fit = fit_spectrum_powerlaw(frequency, flux)

    if fit is None:
        return None

    beta, log_f_1hz = fit

    return {
        "name": name,
        "beta": beta,
        "nu_ref": 1.0,
        "log_f_ref": log_f_1hz,
        "nu_min": float(np.min(frequency)),
        "nu_max": float(np.max(frequency)),
    }


def _anchored_beta(frequency, flux, nu_b, log_f_b):
    """
    Spectral index of a power law forced through (nu_b, F_b).

    log10 F = log_f_b - β log10(ν / ν_b). None when every point
    sits on the break, so the slope is unconstrained.
    """

    x = np.log10(np.asarray(frequency, dtype=float) / nu_b)
    weight = float(np.sum(x * x))

    if weight <= 0:
        return None

    residual = log_f_b - np.log10(np.asarray(flux, dtype=float))

    return float(np.sum(x * residual) / weight)


def fit_spectrum(frequency, flux):
    """
    Broken power law, break in the optical.

    The low-frequency leg runs from radio through optical,
    F_ν ∝ ν^{-β_ro}. The high-frequency leg runs from optical
    through X-ray, F_ν ∝ ν^{-β_ox}. The two meet at the geometric
    mean of the optical points. Each slope is fit to every point
    on that leg, including the whole optical band.

    A missing radio band drops the radio–optical leg. A missing
    X-ray band drops the optical–X-ray leg. The remaining leg is
    a single power law. With neither outer band, the optical
    points alone are fit with a single power law.

    Returns a dict with break_Hz (or None) and legs. Each leg has
    name, beta, nu_ref, log_f_ref, nu_min, and nu_max, and
    log10 F = log_f_ref - beta * log10(ν / nu_ref).
    None when no leg has two distinct frequencies.
    """

    frequency = np.asarray(frequency, dtype=float)
    flux = np.asarray(flux, dtype=float)

    good = np.isfinite(frequency) & np.isfinite(flux) & (frequency > 0) & (flux > 0)

    frequency = frequency[good]
    flux = flux[good]

    if len(frequency) < 2:
        return None

    regime = _spectrum_regimes(frequency)
    radio = regime == "radio"
    optical = regime == "optical"
    xray = regime == "xray"

    has_radio = bool(np.any(radio))
    has_optical = bool(np.any(optical))
    has_xray = bool(np.any(xray))

    if has_radio and has_optical and has_xray:
        nu_b = float(10 ** np.mean(np.log10(frequency[optical])))
        log_f_b = float(np.mean(np.log10(flux[optical])))
        beta_ro = _anchored_beta(
            frequency[radio | optical], flux[radio | optical], nu_b, log_f_b
        )
        beta_ox = _anchored_beta(
            frequency[optical | xray], flux[optical | xray], nu_b, log_f_b
        )

        if beta_ro is not None and beta_ox is not None:
            return {
                "break_Hz": nu_b,
                "legs": [
                    {
                        "name": "radio-optical",
                        "beta": beta_ro,
                        "nu_ref": nu_b,
                        "log_f_ref": log_f_b,
                        "nu_min": float(frequency[radio | optical].min()),
                        "nu_max": nu_b,
                    },
                    {
                        "name": "optical-X-ray",
                        "beta": beta_ox,
                        "nu_ref": nu_b,
                        "log_f_ref": log_f_b,
                        "nu_min": nu_b,
                        "nu_max": float(frequency[optical | xray].max()),
                    },
                ],
            }

    legs = []

    if has_radio and not has_xray:
        mask = radio | optical
        name = "radio-optical" if has_optical else "radio"
        leg = _spectrum_leg(frequency[mask], flux[mask], name)

        if leg is not None:
            legs.append(leg)

    elif has_xray and not has_radio:
        mask = optical | xray
        name = "optical-X-ray" if has_optical else "X-ray"
        leg = _spectrum_leg(frequency[mask], flux[mask], name)

        if leg is not None:
            legs.append(leg)

    elif has_radio and has_xray:
        for mask, name in ((radio, "radio"), (xray, "X-ray")):
            leg = _spectrum_leg(frequency[mask], flux[mask], name)

            if leg is not None:
                legs.append(leg)

    else:
        leg = _spectrum_leg(frequency[optical], flux[optical], "optical")

        if leg is not None:
            legs.append(leg)

    if not legs:
        return None

    return {"break_Hz": None, "legs": legs}


def _spectrum_leg_curve(leg, pad_low, pad_high):
    """Frequencies and flux along one fitted leg."""

    log_lo = np.log10(leg["nu_min"])
    log_hi = np.log10(leg["nu_max"])
    span = max(log_hi - log_lo, 0.3)

    if pad_low:
        log_lo = log_lo - 0.03 * span

    if pad_high:
        log_hi = log_hi + 0.03 * span

    nu_line = np.logspace(log_lo, log_hi, 64)
    log_f = leg["log_f_ref"] - leg["beta"] * np.log10(nu_line / leg["nu_ref"])

    return nu_line, 10**log_f


def _optical_xray_leg(frequency, flux, fit):
    """
    Optical–X-ray slope already fit for this epoch.

    Uses that leg when the spectrum fit produced one. Otherwise fits
    the optical and X-ray points on their own.
    """

    if fit is not None:
        for leg in fit["legs"]:
            if leg["name"] == "optical-X-ray":
                return leg

    frequency = np.asarray(frequency, dtype=float)
    flux = np.asarray(flux, dtype=float)
    regime = _spectrum_regimes(frequency)
    mask = (regime == "optical") | (regime == "xray")

    if np.count_nonzero(mask) < 2:
        return None

    return _spectrum_leg(frequency[mask], flux[mask], "optical-X-ray")


def spectrum_nu_m(frequency, flux, fit):
    """
    Broken power law that rises as ν^{1/3} from the radio and meets
    the optical–X-ray slope.

    The meeting point is ν_m and F_ν,max. The radio points set the
    normalization of the rising leg, F_ν ∝ ν^{1/3}. None when the
    radio anchor or the optical–X-ray slope is missing, or the two
    slopes are parallel.
    """

    ox = _optical_xray_leg(frequency, flux, fit)

    if ox is None:
        return None

    frequency = np.asarray(frequency, dtype=float)
    flux = np.asarray(flux, dtype=float)
    radio = (frequency < SPECTRUM_RADIO_HZ) & (frequency > 0) & (flux > 0)

    if not np.any(radio):
        return None

    nu_radio = frequency[radio]
    f_radio = flux[radio]

    # log10 F = log_f_1hz + (1/3) log10 ν
    log_f_1hz = float(np.mean(np.log10(f_radio) - np.log10(nu_radio) / 3.0))
    beta = float(ox["beta"])
    slope_sum = beta + 1.0 / 3.0

    if abs(slope_sum) < 1e-8:
        return None

    # log10 F = log_f_ox_1hz - β log10 ν
    log_f_ox_1hz = ox["log_f_ref"] + beta * np.log10(ox["nu_ref"])
    log_nu_m = (log_f_ox_1hz - log_f_1hz) / slope_sum
    log_f_max = log_f_1hz + log_nu_m / 3.0
    nu_m = 10**log_nu_m
    f_max = 10**log_f_max

    if not np.isfinite(nu_m) or not np.isfinite(f_max) or nu_m <= 0 or f_max <= 0:
        return None

    return {
        "nu_m": float(nu_m),
        "f_max": float(f_max),
        "nu_radio": float(np.min(nu_radio)),
        "nu_high": float(ox["nu_max"]),
        "log_f_1hz": log_f_1hz,
        "beta_ox": beta,
        "nu_ref": float(ox["nu_ref"]),
        "log_f_ref": float(ox["log_f_ref"]),
    }


def _spectrum_nu_m_curve(peak):
    """Dashed broken power law: ν^{1/3} from the radio, then β_ox."""

    nu_m = peak["nu_m"]
    nu_radio = peak["nu_radio"]
    nu_high = peak["nu_high"]

    nu_rise = np.logspace(np.log10(nu_radio), np.log10(nu_m), 48)
    f_rise = 10 ** (peak["log_f_1hz"] + np.log10(nu_rise) / 3.0)

    nu_fall = np.logspace(np.log10(nu_m), np.log10(nu_high), 48)
    f_fall = 10 ** (
        peak["log_f_ref"] - peak["beta_ox"] * np.log10(nu_fall / peak["nu_ref"])
    )

    return (
        np.concatenate([nu_rise, nu_fall[1:]]),
        np.concatenate([f_rise, f_fall[1:]]),
    )


def _spectrum_nu_m_label(peak):
    """Text placed on the ν_m, F_ν,max point."""

    return "\n".join(
        [
            rf"$\nu_{{\rm m}}={peak['nu_m']:.3g}$ Hz",
            rf"$F_{{\nu,\rm max}}={peak['f_max']:.3g}$ mJy",
        ]
    )


def _spectrum_beta_label(leg):
    """Slope label for one spectrum leg."""

    beta = leg["beta"]

    if leg["name"] == "radio-optical":
        return rf"$\beta_{{\rm ro}}={beta:.2f}$"

    if leg["name"] == "optical-X-ray":
        return rf"$\beta_{{\rm ox}}={beta:.2f}$"

    return rf"$\beta={beta:.2f}$"


def _spectrum_curve(frequency, flux):
    """Frequency-sorted curve, averaging bands that share a frequency."""

    order = np.argsort(frequency)
    frequency = np.asarray(frequency, dtype=float)[order]
    flux = np.asarray(flux, dtype=float)[order]

    nu_out = []
    flux_out = []
    i = 0

    while i < len(frequency):
        j = i + 1

        while j < len(frequency) and np.isclose(frequency[j], frequency[i], rtol=1e-6):
            j += 1

        nu_out.append(frequency[i])
        flux_out.append(float(np.exp(np.mean(np.log(flux[i:j])))))
        i = j

    return np.array(nu_out), np.array(flux_out)


def spectrum_table(spectrum):
    """
    One row per band. Each epoch is its own flux column, low frequency first.
    """

    base = (
        spectrum[["band", "frequency_Hz"]]
        .drop_duplicates()
        .sort_values(["frequency_Hz", "band"], kind="mergesort")
        .set_index(["band", "frequency_Hz"])
    )

    for epoch, piece in spectrum.groupby("epoch_s", sort=True):
        column = f"flux_mJy_{epoch:.0f}s"
        values = piece.set_index(["band", "frequency_Hz"])["flux_mJy"]
        base[column] = values

    return base.reset_index()


def _observations_near_epoch(data, epoch, fraction=0.05):
    """
    Detections within `fraction` of one epoch.

    Returns frequency (Hz), flux (mJy), and flux error. Upper limits
    are left out. The error is 0 when FluxErrs is missing or negative.
    """

    empty = np.array([], dtype=float)

    if data is None or len(data) == 0:
        return empty, empty, empty

    times = pd.to_numeric(data["Times"], errors="coerce").to_numpy(dtype=float)
    fluxes = pd.to_numeric(data["Fluxes"], errors="coerce").to_numpy(dtype=float)
    errors = pd.to_numeric(data["FluxErrs"], errors="coerce").to_numpy(dtype=float)
    freqs = pd.to_numeric(data["Freqs"], errors="coerce").to_numpy(dtype=float)
    upper = _is_upper_limit(data["UL"]).to_numpy()
    epoch = float(epoch)

    near = (
        np.isfinite(times)
        & np.isfinite(fluxes)
        & np.isfinite(freqs)
        & (times > 0)
        & (fluxes > 0)
        & (freqs > 0)
        & (np.abs(times - epoch) <= fraction * epoch)
        & ~upper
    )

    errors = errors[near]
    errors[~np.isfinite(errors) | (errors < 0)] = 0.0

    return freqs[near], fluxes[near], errors


def plot_model_spectrum(spectrum, output=None, data=None):
    """
    One plot: every epoch is a different color.

    Fluxes from the light-curve power law are hollow circles. Detections
    within 5% of that epoch are filled circles with error bars. Each
    epoch is fit with a broken power law: radio through optical and
    optical through X-ray. A missing radio or X-ray band drops that
    leg. β is written on each leg.

    A second, dashed broken power law rises as ν^{1/3} from the radio
    point and follows the optical–X-ray slope once the two meet. That
    point is labeled ν_m and F_ν,max.
    """

    epochs = list(dict.fromkeys(spectrum["epoch_s"].tolist()))
    colors = [f"C{i % 10}" for i in range(len(epochs))]

    fig, ax = plt.subplots(figsize=(4, 2.75))

    fitted_flux = []
    extra_nu = []
    observed_nu = []
    observed_flux = []
    drew_observations = False
    drew_peak = False

    for epoch, color in zip(epochs, colors):
        piece = spectrum[np.isclose(spectrum["epoch_s"], epoch)]
        nu, flux = _spectrum_curve(piece["frequency_Hz"], piece["flux_mJy"])

        model_piece = piece[~piece["measured"]]

        extrapolated = (
            bool(model_piece["extrapolated"].iloc[0]) if len(model_piece) else False
        )
        label = f"{epoch:.3g} s"

        if extrapolated:
            label = label + " (extrap.)"

        fit = fit_spectrum(nu, flux)
        marker_label = label if fit is None else None

        if len(model_piece):
            nu_model, flux_model = _spectrum_curve(
                model_piece["frequency_Hz"], model_piece["flux_mJy"]
            )

            ax.plot(
                nu_model,
                flux_model,
                linestyle="none",
                marker="o",
                color=color,
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=1.1,
                markersize=6.5,
                label=marker_label,
                zorder=3,
            )

            marker_label = None

        nu_obs, flux_obs, err_obs = _observations_near_epoch(data, epoch)

        if len(nu_obs):
            ax.errorbar(
                nu_obs,
                flux_obs,
                yerr=err_obs,
                fmt="o",
                color=color,
                ecolor=color,
                markerfacecolor=color,
                markeredgecolor="black",
                capsize=2,
                markersize=5,
                elinewidth=0.6,
                linestyle="none",
                label=marker_label,
                zorder=4,
            )

            observed_nu.append(nu_obs)
            observed_flux.append(flux_obs)
            drew_observations = True

        if fit is None:
            continue

        for i_leg, leg in enumerate(fit["legs"]):
            pad_low = leg["nu_min"] <= nu.min() * (1 + 1e-6)
            pad_high = leg["nu_max"] >= nu.max() * (1 - 1e-6)
            nu_line, flux_line = _spectrum_leg_curve(leg, pad_low, pad_high)

            fitted_flux.append(flux_line)

            ax.plot(
                nu_line,
                flux_line,
                "-",
                color=color,
                linewidth=1.8,
                label=label if i_leg == 0 else None,
                zorder=2,
            )

            nu_mid = np.sqrt(leg["nu_min"] * leg["nu_max"])
            f_mid = 10 ** (
                leg["log_f_ref"] - leg["beta"] * np.log10(nu_mid / leg["nu_ref"])
            )

            ax.annotate(
                _spectrum_beta_label(leg),
                xy=(nu_mid, f_mid),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=color,
                fontsize=11,
                annotation_clip=False,
                clip_on=False,
                zorder=5,
            )

        peak = spectrum_nu_m(nu, flux, fit)

        if peak is not None:
            nu_peak, flux_peak = _spectrum_nu_m_curve(peak)

            extra_nu.append(nu_peak)
            fitted_flux.append(flux_peak)
            drew_peak = True

            ax.plot(
                nu_peak,
                flux_peak,
                "--",
                color=color,
                linewidth=1.2,
                zorder=2,
            )

            ax.plot(
                peak["nu_m"],
                peak["f_max"],
                linestyle="none",
                marker="+",
                color=color,
                markersize=8,
                markeredgewidth=1.2,
                zorder=5,
            )

            ax.annotate(
                _spectrum_nu_m_label(peak),
                xy=(peak["nu_m"], peak["f_max"]),
                xytext=(-4, 8),
                textcoords="offset points",
                ha="right",
                va="bottom",
                color=color,
                fontsize=8,
                annotation_clip=False,
                clip_on=False,
                zorder=5,
            )

    nu_all = [spectrum["frequency_Hz"].to_numpy()]
    flux_values = [spectrum["flux_mJy"].to_numpy()]

    if fitted_flux:
        flux_values.extend(fitted_flux)

    if extra_nu:
        nu_all.extend(extra_nu)

    if observed_nu:
        nu_all.extend(observed_nu)
        flux_values.extend(observed_flux)

    nu_all = np.concatenate(nu_all)
    flux_all = np.concatenate(flux_values)

    log_nu = np.log10(nu_all)
    pad_nu = 0.04 * max(log_nu.max() - log_nu.min(), 0.3)

    ax.set_xlim(10 ** (log_nu.min() - pad_nu), 10 ** (log_nu.max() + pad_nu))

    log_f = np.log10(flux_all)
    pad_f = 0.08 * max(log_f.max() - log_f.min(), 0.3)

    ax.set_ylim(10 ** (log_f.min() - pad_f), 10 ** (log_f.max() + pad_f))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Frequency (Hz)")
    ax.set_ylabel(r"Flux density (mJy)")
    ax.grid(True, which="both", alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()

    if (~spectrum["measured"]).any():
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markerfacecolor="none",
                markeredgecolor="0.2",
                markeredgewidth=1.1,
                markersize=6.5,
            )
        )
        labels.append("power law")

    if drew_observations:
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markerfacecolor="0.2",
                markeredgecolor="black",
                markersize=5,
            )
        )
        labels.append("observed")

    if drew_peak:
        handles.append(
            Line2D(
                [],
                [],
                linestyle="--",
                color="0.2",
                linewidth=1.2,
            )
        )
        labels.append(r"$\nu_m$")

    ax.legend(handles, labels, loc="best", fontsize=9)

    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight", format="pdf")

        print(f"Saved spectrum to: {output}")

    else:
        plt.show()

    plt.close(fig)


def print_spectrum(spectrum):
    """Print the model spectrum, one epoch at a time."""

    nu_lo = spectrum["frequency_Hz"].min()
    nu_hi = spectrum["frequency_Hz"].max()

    print()
    print("=" * 70)
    print(f"Model spectrum: {nu_lo:.3g}–{nu_hi:.3g} Hz")
    print("=" * 70)

    for epoch, piece in spectrum.groupby("epoch_s", sort=True):
        model_rows = piece[~piece["measured"]]
        note = ""

        if len(model_rows) and bool(model_rows["extrapolated"].iloc[0]):
            note = " (extrapolated)"

        print()
        print(f"{epoch:.6g} s{note}")

        nu, flux = _spectrum_curve(piece["frequency_Hz"], piece["flux_mJy"])
        fit = fit_spectrum(nu, flux)

        if fit is not None:
            if fit["break_Hz"] is not None:
                print(f"  break = {fit['break_Hz']:.3g} Hz")

            for leg in fit["legs"]:
                print(f"  {leg['name']}: beta = {leg['beta']:.3f}    F_nu ∝ nu^(-beta)")

            peak = spectrum_nu_m(nu, flux, fit)

            if peak is not None:
                print(
                    f"  nu_m = {peak['nu_m']:.3g} Hz"
                    f"    F_nu,max = {peak['f_max']:.3g} mJy"
                )
                print("  dashed: F_nu ∝ nu^(+1/3) from the radio to nu_m, then beta_ox")

        for row in piece.itertuples(index=False):
            origin = "  (measured)" if row.measured else ""

            print(
                f"  {row.band:<16s}  {row.frequency_Hz:.6g} Hz"
                f"    {row.flux_mJy:.6g} mJy{origin}"
            )


def write_spectrum(data, fits, lightcurve_output):
    """Evaluate, print, and save the spectrum next to the light-curve figure."""

    print()
    print("Computing the model spectrum")

    spectrum = spectrum_from_fit(data, fits)

    if spectrum is None or len(spectrum) == 0:
        print("  No fitted band has a frequency; spectrum not written.")

        return None

    print_spectrum(spectrum)

    path = Path(lightcurve_output)
    csv_path = path.with_name(path.stem + "_spectrum.csv")
    pdf_path = path.with_name(path.stem + "_spectrum.pdf")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    spectrum_table(spectrum).to_csv(csv_path, index=False)

    print(f"\nSaved spectrum table to: {csv_path}")

    plot_model_spectrum(spectrum, str(pdf_path), data)

    return spectrum


# ============================================================
# Main
# ============================================================


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Fit GRB light curves with single, broken, or double-broken power laws."
        )
    )

    parser.add_argument("input", help="Input CSV file")

    parser.add_argument(
        "--model",
        choices=["single", "broken", "double"],
        default="single",
        help="Model to fit",
    )

    parser.add_argument(
        "--bands",
        nargs="+",
        default=None,
        help=(
            "Filters to fit. If omitted, every filter in the file is fit. "
            "With --common, these bands share one power law."
        ),
    )

    parser.add_argument(
        "--common",
        action="store_true",
        help=(
            "Fit one power law to the selected bands at once. "
            "Temporal indices and break times are shared; each band "
            "has its own normalization. Every filter in the file is "
            "drawn together on one plot."
        ),
    )

    parser.add_argument(
        "--break-epoch",
        type=float,
        default=None,
        help=(
            "Force one break at this time (seconds since trigger). "
            "Used with --model broken (the only break) or double "
            "(one break fixed, the other free)."
        ),
    )

    parser.add_argument(
        "--spectrum",
        action="store_true",
        help=(
            "Evaluate the fitted flux from the lowest to the highest "
            "frequency in the data at six times spaced logarithmically "
            "from 1e3 s to 1e6 s. Fit a broken power law, radio through "
            "optical and optical through X-ray, and write a spectrum "
            "plot and table. A leg is omitted when its outer band is missing."
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output figure filename. If omitted, written to "
            "output/<data>_<bands>_<model>.pdf"
        ),
    )

    parser.add_argument(
        "--start-time",
        type=float,
        default=None,
        help=(
            "Only use observations after this time (seconds since trigger). "
            "The bound is exclusive."
        ),
    )

    parser.add_argument(
        "--end-time",
        type=float,
        default=None,
        help=(
            "Only use observations before this time (seconds since trigger). "
            "The bound is exclusive."
        ),
    )

    args = parser.parse_args()

    if args.break_epoch is not None:
        if args.model not in ("broken", "double"):
            parser.error("--break-epoch requires --model broken or double")

        if args.break_epoch <= 0:
            parser.error("--break-epoch must be positive (seconds since trigger)")

    if args.start_time is not None and not np.isfinite(args.start_time):
        parser.error("--start-time must be a finite number of seconds")

    if args.end_time is not None and not np.isfinite(args.end_time):
        parser.error("--end-time must be a finite number of seconds")

    if (
        args.start_time is not None
        and args.end_time is not None
        and args.start_time >= args.end_time
    ):
        parser.error("--start-time must be earlier than --end-time")

    # --------------------------------------------------------
    # Read data
    # --------------------------------------------------------

    data = pd.read_csv(args.input)

    required_columns = ["Times", "Filt", "Freqs", "Fluxes", "FluxErrs", "UL"]

    missing = [c for c in required_columns if c not in data.columns]

    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    # --------------------------------------------------------
    # Clean basic data
    # --------------------------------------------------------

    data["Times"] = pd.to_numeric(data["Times"], errors="coerce")

    data["Fluxes"] = pd.to_numeric(data["Fluxes"], errors="coerce")

    data["FluxErrs"] = pd.to_numeric(data["FluxErrs"], errors="coerce")

    data = data.dropna(subset=["Times", "Fluxes"])

    n_loaded = len(data)

    if args.start_time is not None:
        data = data[data["Times"] > args.start_time]

    if args.end_time is not None:
        data = data[data["Times"] < args.end_time]

    data = data.copy()

    if (args.start_time is not None or args.end_time is not None) and data.empty:
        window = []
        if args.start_time is not None:
            window.append(f"t > {args.start_time:.6g} s")
        if args.end_time is not None:
            window.append(f"t < {args.end_time:.6g} s")
        raise ValueError("No observations with " + " and ".join(window))

    # --------------------------------------------------------
    # Determine bands
    # --------------------------------------------------------

    in_file = sorted(data["Filt"].astype(str).unique())

    if args.bands is None:
        fit_bands = in_file

    else:
        unknown = [band for band in args.bands if band not in set(in_file)]

        if unknown:
            print("Bands not in the file (skipped): " + ", ".join(unknown))

        fit_bands = [band for band in args.bands if band in set(in_file)]

    if args.common:
        plot_bands = list(
            dict.fromkeys(
                fit_bands + [band for band in in_file if band not in set(fit_bands)]
            )
        )

    else:
        plot_bands = fit_bands

    print()
    print("=" * 70)
    print("GRB LIGHT-CURVE FIT")
    print("=" * 70)

    print(f"Input : {args.input}")

    print(f"Model : {args.model}")

    if args.common:
        print("Mode  : common power law")

        print(f"Fit   : {', '.join(fit_bands) if fit_bands else '(none)'}")

        print(f"Plot  : {', '.join(plot_bands) if plot_bands else '(none)'}")

    else:
        print(f"Bands : {', '.join(plot_bands) if plot_bands else '(none)'}")

    if args.break_epoch is not None:
        print(f"Break : {args.break_epoch:.6g} s (fixed)")

    if args.start_time is not None or args.end_time is not None:
        start = f"{args.start_time:.6g} s" if args.start_time is not None else "-inf"
        end = f"{args.end_time:.6g} s" if args.end_time is not None else "+inf"
        print(f"Time  : {start} < t < {end} ({len(data)} of {n_loaded} rows)")

    if args.output is None:
        stem = Path(args.input).stem
        band_part = "_".join(fit_bands) if fit_bands else "none"
        model_part = f"common_{args.model}" if args.common else args.model
        output = Path("output") / f"{stem}_{band_part}_{model_part}.pdf"
    else:
        output = Path(args.output)

    output.parent.mkdir(parents=True, exist_ok=True)
    output = str(output)

    print(f"Output: {output}")

    # --------------------------------------------------------
    # Fit
    # --------------------------------------------------------

    fits = {}

    if args.common:
        print()
        print(f"Fitting a common {args.model} power law to: {', '.join(fit_bands)}")

        fits = fit_common(data, fit_bands, plot_bands, args.model, args.break_epoch)

        print_common_result(fits, fit_bands)

    else:
        for band in fit_bands:
            print()
            print(f"Fitting band: {band}")

            df_band = data[data["Filt"].astype(str) == band].copy()

            fit = fit_band(df_band, args.model, args.break_epoch)

            fits[band] = fit

            if fit is not None:
                print_fit_result(band, fit)

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    if plot_bands and args.common:
        plot_common_results(data, fits, args.model, plot_bands, output)

    elif plot_bands:
        plot_results(data, fits, args.model, plot_bands, output)

        combined = str(Path(output).with_name(Path(output).stem + "_allbands.pdf"))

        plot_all_fitted_bands(data, fits, args.model, plot_bands, combined)

    else:
        print("\nNo bands to plot; figure not written.")

    if args.spectrum:
        write_spectrum(data, fits, output)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()
