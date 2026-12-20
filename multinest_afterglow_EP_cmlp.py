"""
Multinest script for Jetsimpy EP model with CMLP priors.
Sample command: mpirun -n 15 --oversubscribe python multinest_afterglow_EP_cmlp.py \
    --jetType tophat -z 0.36 --livepoints 200 --fullobsfile data/GRB230812B_modeling_v2.csv \
        --plot-spectrum --plot-break-frequencies --priors 230812B \
            --label v2theirs3 --obsfile data/GRB230812B_modeling_v2_theirs.csv
"""

import json
import os
import random
import datetime
import time
import warnings

import sys
import re

import jetsimpy
import corner
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymultinest
import pymultinest.analyse as analyse

import astropy
from astropy.cosmology import Planck15 as cosmo
from scipy import stats
from scipy.optimize import curve_fit, minimize, newton
from scipy.special import erf
import logging
import argparse
import requests
import sys
import warnings

from afterglow_model import (
    PLOT_DATA_FILENAME,
    add_afterglow_library_argument,
    compute_plot_data,
    load_plot_data,
    model,
    save_plot_data,
    set_afterglow_library,
)
from afterglow_plot import (
    break_frequency_evolution_plot,
    characteristic_trajectory_plot,
    lc_plot,
    residual_plot,
    spectrum_plot,
)
from print_params import (
    analyze_parameter_constraints,
    format_dict_table,
    format_parameters_table,
)
from priors import priors_map, priors_generic
from lc_plot_settings import lc_plot_settings_default, lc_plot_settings_map
from plot_afterglow_lc import (
    LC_PLOT_CONFIG_FILENAME,
    build_lc_plot_config,
    write_lc_plot_config,
)

from mpi4py import MPI


#### telegram:
tele_token = os.environ["Tele_GITbot_Token"]
chat_id = os.environ["Tele_Transient_chat_id"]


def params_for_jetsimpy_model(params):
    """Copy params for model().

    Sets ``spreading`` from ``--spreading``, ``ssc`` from ``--ssc``, ``kn``
    from ``--kn``, reverse-shock flags from ``--rvs`` / ``--rvs-ssc`` /
    ``--rvs-kn``, engine duration ``tau`` from ``--tau``, and ``use_ul`` from
    ``--use_ul`` (flags as 0 or 1). With ``--use_ksi``, sets logthv from
    logksi + logthc (thv = xi * thc).
    """

    p = dict(params)
    p["spreading"] = int(args.spreading)
    p["ssc"] = int(args.ssc)
    p["kn"] = int(args.kn)
    p["rvs"] = int(args.rvs)
    p["rvs_ssc"] = int(args.rvs_ssc)
    p["rvs_kn"] = int(args.rvs_kn)
    p["tau"] = float(args.tau)
    if args.resolutions is not None:
        p["resolutions"] = tuple(float(x) for x in args.resolutions)
    p["use_ul"] = int(args.use_ul)
    p.pop("logsigsys", None)

    if args.use_ksi:
        if "logksi" in p:
            p["logthv"] = p["logksi"] + p["logthc"]
            del p["logksi"]
        elif "ksi" in p:
            p["logthv"] = np.log10(p["ksi"]) + p["logthc"]
            del p["ksi"]
        else:
            raise ValueError("logksi or ksi not in params")

    # print("p:", p)
    return p


def Tele_alert(tele_token, chat_id, message):
    try:
        url = f"https://api.telegram.org/bot{tele_token}/sendMessage?chat_id={chat_id}&text={message}"
        print(requests.get(url).json())
    except Exception as e:
        print("Error in sending message : " + str(e))


######################


def log_prior(cube, ndim, nparams):
    for i, name in enumerate(param_names):
        if priors_uniform[name]["low"] == priors_uniform[name]["high"]:
            continue
        if name == "thc" or name == "thv":
            pmin = priors_uniform[name]["low"]
            pmax = priors_uniform[name]["high"]
            cube[i] = np.arccos(np.cos(pmin) - cube[i] * (np.cos(pmin) - np.cos(pmax)))
        else:
            pmin = priors_uniform[name]["low"]
            pmax = priors_uniform[name]["high"]
            cube[i] = pmin + (pmax - pmin) * cube[i]  # scale [0,1] to [min,max]


################################################

maxllh = -1e6
count = 0


def build_obs_weights(filt_values, band_targets=None):
    """
    Build per-observation weights so each band's cumulative weight matches target.
    If band_targets is None, each identified band gets cumulative weight 1.
    """
    filt_arr = np.asarray(filt_values, dtype=str)
    n_obs = len(filt_arr)
    if n_obs == 0:
        return np.array([], dtype=float)

    band_labels = np.array(filt_arr, copy=True)
    if band_targets is not None:
        # Use the configured band key (prefix match) for grouping when provided.
        sorted_keys = sorted(band_targets.keys(), key=len, reverse=True)
        for i, band in enumerate(filt_arr):
            for key in sorted_keys:
                if band.startswith(key):
                    band_labels[i] = key
                    break

    obs_weights_local = np.zeros(n_obs, dtype=float)
    unique_bands, counts = np.unique(band_labels, return_counts=True)
    for band_name, count in zip(unique_bands, counts):
        cumulative_weight = (
            float(band_targets.get(band_name, 1.0)) if band_targets is not None else 1.0
        )
        per_obs_weight = cumulative_weight / float(count)
        obs_weights_local[band_labels == band_name] = per_obs_weight
    return obs_weights_local


# Quoted upper limits whose FluxErrs are below this fraction of the limit
# are placeholders (zero, or a failed magnitude conversion), not uncertainties.
UL_MIN_FRACTIONAL_ERROR = 1e-4
LLH_PENALTY = -1e100
# redback GaussianLikelihoodWithUpperLimits default: the quoted limit is this
# many sigma, so the measurement sigma is F_lim / REDBACK_UPPER_LIMIT_SIGMA.
REDBACK_UPPER_LIMIT_SIGMA = 3.0


def load_observations(
    path,
    *,
    use_ul,
    overweight_errors,
    use_band_weights,
    equal_band_weights,
    band_weights,
):
    """Load the observation CSV and build the arrays used by the likelihood.

    Prints the Gaussian log-determinant of the fractional flux errors.
    """
    data = pd.read_csv(path)
    required_columns = ["Times", "Freqs", "Fluxes", "FluxErrs"]

    if not all(col in data.columns for col in required_columns):
        logger.error(f"Input CSV file is missing required columns: {required_columns}")
        raise ValueError(
            f"Input CSV file is missing required columns: {required_columns}"
        )

    if "UL" in data.columns:
        ul_mask = (
            data["UL"]
            .astype(str)
            .str.strip()
            .str.upper()
            .isin({"Y", "YES", "TRUE", "T", "1"})
        )
        if not use_ul:
            n_ul = int(ul_mask.sum())
            data = data.loc[~ul_mask]
            logger.info(
                "Dropped %d upper-limit rows (pass --use_ul to include them in the fit).",
                n_ul,
            )
        else:
            logger.info(
                "Considering upper limits in likelihood as requested (--use_ul set)."
            )

    data = data[data["Fluxes"] > 0]  # taking detections only
    if len(data) == 0:
        logger.error("len of the input data is zero")

    obs_time = data["Times"].to_numpy()  # time in seconds
    obs_nu = data["Freqs"].to_numpy()  # in Hz
    obs_flux = data["Fluxes"].to_numpy()  # in mJy
    obs_flux_err = data["FluxErrs"].to_numpy()  # in mJy
    if overweight_errors:
        min_err = 0.1 * obs_flux
        n_floored = int(np.sum(obs_flux_err < min_err))
        obs_flux_err = np.maximum(obs_flux_err, min_err)
        logger.info(
            "Floored flux errors at 10%% of flux for %d/%d points",
            n_floored,
            len(obs_flux_err),
        )

    if use_ul and "UL" in data.columns:
        obs_ul = (
            data["UL"]
            .astype(str)
            .str.strip()
            .str.upper()
            .isin({"Y", "YES", "TRUE", "T", "1"})
            .to_numpy()
        )
    else:
        obs_ul = np.zeros(len(obs_flux), dtype=bool)

    det = ~obs_ul
    bad_det = det & (~np.isfinite(obs_flux_err) | (obs_flux_err <= 0))
    if np.any(bad_det):
        n_bad = int(bad_det.sum())
        logger.error("%d detections have non-positive or non-finite FluxErrs", n_bad)
        raise ValueError(f"{n_bad} detections have non-positive or non-finite FluxErrs")

    # σ on ln(flux). Fixed by the data, so the normalization is constant.
    sigma_ln = np.full(len(obs_flux), np.nan, dtype=float)
    det_lognorm = np.zeros(len(obs_flux), dtype=float)
    sigma_ln[det] = obs_flux_err[det] / obs_flux[det]
    det_lognorm[det] = -0.5 * np.log(2.0 * np.pi * sigma_ln[det] ** 2)
    logger.info(
        "Detections enter as a Gaussian in ln(flux), sigma = FluxErrs/Fluxes, "
        "n_det=%d.",
        int(det.sum()),
    )

    # Linear-flux uncertainty for the censored upper-limit term.
    sigma_ul = np.full(len(obs_flux), np.nan, dtype=float)
    if np.any(obs_ul):
        sigma_ul[obs_ul] = obs_flux_err[obs_ul]
        missing_ul = obs_ul & (
            ~np.isfinite(sigma_ul)
            | (sigma_ul <= 0)
            | (sigma_ul < UL_MIN_FRACTIONAL_ERROR * obs_flux)
        )
        n_missing_ul = int(missing_ul.sum())
        if n_missing_ul:
            sigma_ul[missing_ul] = obs_flux[missing_ul] / REDBACK_UPPER_LIMIT_SIGMA
            logger.info(
                "Treating %d upper limits with missing or unusable FluxErrs "
                "as 3-sigma limits (sigma = flux/3). Fractional errors below "
                "%.0e are unusable.",
                n_missing_ul,
                UL_MIN_FRACTIONAL_ERROR,
            )
        logger.info(
            "Upper limits enter as ln Φ((F_lim - F_model) / sigma), n_ul=%d.",
            int(obs_ul.sum()),
        )

    err = np.where(obs_flux > 0, obs_flux_err / obs_flux, np.inf)
    err = np.where(err <= 0, np.finfo(float).tiny, err)
    logdet = np.sum(np.log(2.0 * np.pi * err**2))
    # print(f"logdet: {logdet}")

    obs_weights = np.ones(len(obs_flux), dtype=float)
    if use_band_weights and equal_band_weights:
        logger.warning(
            "Both --use_band_weights and --equal_band_weights are set; "
            "using band_weights cumulative targets."
        )
    if use_band_weights:
        obs_weights = build_obs_weights(data["Filt"], band_targets=band_weights)
        logger.info(
            f"Applied configured cumulative band weights: {band_weights}; "
            f"total weight={np.sum(obs_weights):.3f}"
        )
    elif equal_band_weights:
        obs_weights = build_obs_weights(data["Filt"], band_targets=None)
        logger.info(
            "Applied equal cumulative band weights (1 per band); "
            f"total weight={np.sum(obs_weights):.3f}"
        )

    obs_table = data[["Times", "Filt", "Fluxes"]].rename(
        columns={"Times": "time_s", "Filt": "band", "Fluxes": "flux_mJy"}
    )
    logger.info(
        "Observations table (%d total):\n%s",
        len(obs_table),
        obs_table.to_string(index=False, float_format=lambda x: f"{x:.4g}"),
    )
    logger.info(f"Observations file has {len(obs_flux)} records.")

    return (
        obs_time,
        obs_nu,
        obs_flux,
        obs_flux_err,
        obs_ul,
        sigma_ln,
        det_lognorm,
        sigma_ul,
        err,
        logdet,
        obs_weights,
    )


def log_likelihood_old(cube, ndim, nparams):
    # in log space
    params = {name: cube[i] for i, name in enumerate(param_names)}
    for name in priors_uniform.keys():
        if priors_uniform[name]["low"] == priors_uniform[name]["high"]:
            params[name] = priors_uniform[name]["low"]
    params["jetType"] = args.jetType
    params["z"] = args.redshift
    # print("params:", params)
    try:
        model_flux = model(obs_time, obs_nu, params_for_jetsimpy_model(params))
        # print("model_flux:", model_flux)
    except Exception as e:
        logger.warning("log_likelihood: model failed (%s); returning penalty llh", e)
        return -1e100

    # Residuals and chi2 term
    residual = 1 - (model_flux / obs_flux)
    if np.any(obs_ul):
        # For upper limits: very high residual if model exceeds limit, else zero
        residual[obs_ul] = np.where(
            model_flux[obs_ul] > obs_flux[obs_ul],
            1e10,  # Infinite penalty if model exceeds the upper limit
            0.0,  # Zero penalty if model respects the limit
        )

    try:
        chi2_terms = 0.5 * (residual / err) ** 2
    except RuntimeWarning as e:
        print("Residual min/max:", np.nanmin(residual), np.nanmax(residual))
        print("Err min/max:", np.nanmin(err), np.nanmax(err))
        # print("Ratio min/max:", np.nanmin(ratio), np.nanmax(ratio))
        print("Any inf residual:", np.isinf(residual).any())
        print("Any inf err:", np.isinf(err).any())

        warnings.filterwarnings("error", category=RuntimeWarning)
        print(f"Fatal RuntimeWarning: {e}")
        sys.exit(1)

    if args.use_band_weights or args.equal_band_weights:
        chi2_terms *= obs_weights
    chi2 = np.sum(chi2_terms)
    # logger.info(f"weighted residuals={residuals}")
    # llh = -0.5 * np.sum(residuals**2)
    llh = -0.5 * logdet - chi2
    global count
    count += 1
    if count % 1000 == 0:
        logger.info(f"count={count}, llh={llh}")
    global maxllh
    if llh > maxllh:
        maxllh = llh
        # params_str = ", ".join( f"{param}={cube[i]:.8f}" for i, param in enumerate(param_names))
        # logger.info(f"Log-likelihood: {llh}, {params_str}, \nobs_flux={obs_flux}\n, model_flux={model_flux}")
    # print("llh:", llh)
    return llh


def log_likelihood_1(cube, ndim, nparams):
    """Log-normal detections and censored linear-flux upper limits.

    Detections, with σ_ln = σ_F / F:

        ln L = -1/2 ln(2π σ_ln²) - 1/2 [ln(F / F_model) / σ_ln]²

    Upper limits, with σ_F the flux error (or F_lim/3 when that error is
    unusable):

        ln L = ln Φ((F_lim - F_model) / σ_F)

    Band weights multiply the whole per-point term, normalization included.
    """
    params = {name: cube[i] for i, name in enumerate(param_names)}
    for name in priors_uniform.keys():
        if priors_uniform[name]["low"] == priors_uniform[name]["high"]:
            params[name] = priors_uniform[name]["low"]
    params["jetType"] = args.jetType
    params["z"] = args.redshift
    try:
        model_flux = model(obs_time, obs_nu, params_for_jetsimpy_model(params))
    except Exception as e:
        logger.warning("log_likelihood: model failed (%s); returning penalty llh", e)
        logger.warning("params: %s, obs_time: %s, obs_nu: %s", params, obs_time, obs_nu)
        return LLH_PENALTY

    model_flux = np.asarray(model_flux, dtype=float).reshape(-1)
    if (
        model_flux.size != obs_flux.size
        or not np.all(np.isfinite(model_flux))
        or np.any(model_flux <= 0.0)
    ):
        return LLH_PENALTY

    lnl = np.empty(obs_flux.shape, dtype=float)
    det = ~obs_ul
    if np.any(det):
        log_pull = np.log(obs_flux[det] / model_flux[det]) / sigma_ln[det]
        lnl[det] = det_lognorm[det] - 0.5 * log_pull**2
    if np.any(obs_ul):
        lnl[obs_ul] = stats.norm.logcdf(
            (obs_flux[obs_ul] - model_flux[obs_ul]) / sigma_ul[obs_ul]
        )

    llh = float(np.sum(lnl * obs_weights))
    if not np.isfinite(llh):
        return LLH_PENALTY

    global count
    count += 1
    if count % 1000 == 0:
        logger.info(f"count={count}, llh={llh}")
    global maxllh
    if llh > maxllh:
        maxllh = llh
    return llh


def log_likelihood_redback(cube, ndim, nparams):
    """Gaussian flux likelihood used by redback.

    Detections follow ``GaussianLikelihood``: with residual F - F_model and
    sigma = FluxErrs,

        ln L = -1/2 (residual / sigma)^2 - 1/2 ln(2 pi sigma^2)

    With ``--fit_sigma_sys``, the detection sigma becomes
    sqrt(FluxErrs^2 + (sigma_sys * F)^2), with sigma_sys = 10**logsigsys a
    fractional systematic shared by all detections.

    Upper limits follow ``GaussianLikelihoodWithUpperLimits``, with sigma the
    row's FluxErrs. Rows whose FluxErrs is a placeholder fall back to the
    redback default of a 3-sigma limit, sigma = F_lim / 3. Then

        ln L = ln Phi((F_lim - F_model) / sigma)

    with Phi the standard-normal CDF, clipped to [1e-30, 1 - 1e-30] before
    the log. Band weights are not applied.
    """
    params = {name: cube[i] for i, name in enumerate(param_names)}
    for name in priors_uniform.keys():
        if priors_uniform[name]["low"] == priors_uniform[name]["high"]:
            params[name] = priors_uniform[name]["low"]
    params["jetType"] = args.jetType
    params["z"] = args.redshift
    try:
        model_flux = model(obs_time, obs_nu, params_for_jetsimpy_model(params))
    except Exception as e:
        logger.warning(
            "log_likelihood_redback: model failed (%s); returning penalty llh", e
        )
        return LLH_PENALTY

    model_flux = np.asarray(model_flux, dtype=float).reshape(-1)
    if model_flux.size != obs_flux.size or not np.all(np.isfinite(model_flux)):
        return LLH_PENALTY

    det = ~obs_ul
    if np.any(det):
        residual = obs_flux[det] - model_flux[det]
        sigma = obs_flux_err[det]
        if "logsigsys" in params:
            sigma = np.hypot(sigma, 10.0 ** params["logsigsys"] * obs_flux[det])
        detection_ll = np.sum(
            -((residual / sigma) ** 2) / 2 - np.log(2 * np.pi * sigma**2) / 2
        )
    else:
        detection_ll = 0.0

    if np.any(obs_ul):
        standardized = (obs_flux[obs_ul] - model_flux[obs_ul]) / sigma_ul[obs_ul]
        cdf_values = 0.5 * (1.0 + erf(standardized / np.sqrt(2.0)))
        cdf_values = np.clip(cdf_values, 1e-30, 1.0 - 1e-30)
        ul_ll = np.sum(np.log(cdf_values))
    else:
        ul_ll = 0.0

    llh = float(np.nan_to_num(detection_ll + ul_ll))

    global count
    count += 1
    if count % 1000 == 0:
        logger.info(f"count={count}, llh={llh}")
    global maxllh
    if llh > maxllh:
        maxllh = llh
    return llh


def numbers_only_title(val, q, labels):
    return f"{val:.3f}$^{{+{q[1] - val:.2f}}}_{{-{val - q[0]:.2f}}}$"


def draw_figures(basedir, plot_data, name_suffix="", parameter_label="median"):
    """Draw light-curve and optional diagnostic figures from plot arrays.

    ``name_suffix`` is appended to each output filename so a second set of
    figures (for example best-fit parameters) does not replace the first.
    """
    lc_plot(
        basedir,
        plot_data,
        hide_z_text=args.hide_z_text,
        plot_settings=lc_plot_settings,
        name_suffix=name_suffix,
    )

    if args.plot_spectrum:
        spectrum_plot(basedir, plot_data, name_suffix=name_suffix)
        characteristic_trajectory_plot(basedir, plot_data, name_suffix=name_suffix)

    if args.plot_break_frequencies:
        break_frequency_evolution_plot(
            basedir,
            plot_data,
            name_suffix=name_suffix,
            parameter_label=parameter_label,
        )

    if args.plot_residuals.strip():
        for filt in (s.strip() for s in args.plot_residuals.split(",") if s.strip()):
            logger.info("Creating residual plot for filter %r", filt)
            residual_plot(
                basedir,
                plot_data,
                filt=filt,
                plot_settings=lc_plot_settings,
                name_suffix=name_suffix,
            )


################################################

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


parser = argparse.ArgumentParser()
parser.add_argument("--jetType", type=str, default="tophat")
add_afterglow_library_argument(parser)
parser.add_argument(
    "--spreading",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "Enable lateral jet spreading in VegasAfterglow. "
        "Use --no-spreading to turn it off (default)."
    ),
)
parser.add_argument(
    "--ssc",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Enable synchrotron self-Compton and inverse Compton cooling in "
        "VegasAfterglow (default). Use --no-ssc for synchrotron cooling only."
    ),
)
parser.add_argument(
    "--kn",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Enable Klein-Nishina corrections to inverse Compton cooling in "
        "VegasAfterglow (default). Requires SSC. Use --no-kn for the "
        "Thomson cross-section."
    ),
)
parser.add_argument(
    "--rvs",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "Enable reverse-shock emission in VegasAfterglow. "
        "Use --no-rvs to leave it off (default). Ignored for jetsimpy."
    ),
)
parser.add_argument(
    "--rvs-ssc",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "Enable reverse-shock synchrotron self-Compton in VegasAfterglow "
        "(implies --rvs). Use --no-rvs-ssc to leave it off (default)."
    ),
)
parser.add_argument(
    "--rvs-kn",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Klein-Nishina corrections for reverse-shock SSC (default on when "
        "--rvs-ssc is set). Use --no-rvs-kn for Thomson RS SSC."
    ),
)
parser.add_argument(
    "--tau",
    type=float,
    default=1.0,
    help=(
        "Central-engine duration in seconds for VegasAfterglow "
        "(jet duration; important for the reverse shock). Default: 1."
    ),
)
parser.add_argument(
    "--resolutions",
    type=float,
    nargs=3,
    default=None,
    metavar=("PHI", "THETA", "T"),
    help=(
        "VegasAfterglow grid resolution (phi_ppd, theta_ppd, t_ppd); "
        "larger values = finer grid. Default: library default, or "
        "(0.06, 0.2, 10) when --rvs/--rvs-ssc is set. Example for a finer "
        "theta grid: --resolutions 0.06 0.5 10"
    ),
)
parser.add_argument("--livepoints", type=int, default=500)
parser.add_argument("--label", type=str, default="")
parser.add_argument("--obsfile", type=str, default="multinest_EP/mcmc_df_trunc.csv")
parser.add_argument("--fullobsfile", type=str, default="multinest_EP/mcmc_df.csv")
parser.add_argument("--alert", action="store_true", help="Enable telegram alert.")
run_mode = parser.add_mutually_exclusive_group()
run_mode.add_argument(
    "--post_process_only",
    action="store_true",
    help=(
        "Skip sampling. Recompute plot data from the posterior median "
        "parameters of a previous run, then draw the figures."
    ),
)
run_mode.add_argument(
    "--plot-only",
    action="store_true",
    help=(
        "Skip sampling and model evaluation. Draw figures again from the "
        "saved plot data."
    ),
)
parser.add_argument(
    "--use_band_weights",
    action="store_true",
    help="weights for residuals in diff bands.",
)
parser.add_argument(
    "--equal_band_weights",
    action="store_true",
    help="set cumulative weight to 1 for each observed band.",
)
parser.add_argument(
    "--use_ksi",
    action="store_true",
    help=(
        "Sample log10(xi) with xi = theta_v/theta_c instead of log10(theta_v); "
        "theta_v is set to xi * theta_c."
    ),
)
parser.add_argument("-z", "--redshift", type=float, default=0, help="redshift")
parser.add_argument(
    "--plot-residuals",
    type=str,
    default="",
    help=(
        "Comma-separated filter names (Filt column) for residual plots after the "
        'light-curve plot, e.g. "g,r,i" or "X-ray(10keV)". Ignored if empty.'
    ),
)
parser.add_argument(
    "--plot-spectrum",
    action="store_true",
    help=(
        "After the light-curve plot, plot modeled spectrum vs frequency at "
        "log-spaced times (1 s to 1e6 s) using jet.Flux() and median parameters."
    ),
)
parser.add_argument(
    "--plot-break-frequencies",
    action="store_true",
    help=(
        "After the light-curve plot, plot evolution of synchrotron break frequencies "
        "nu_m and nu_c using median inferred parameters (analytical scalings if jet "
        "type is tophat, otherwise inferred from Jet.Flux synchrotron spectra)."
    ),
)

parser.add_argument(
    "--priors",
    type=str,
    default="generic",
    help="Priors set to use (e.g. 'generic', 'dirty_fireball' or 'structured_offaxis')",
)
parser.add_argument(
    "--lc-plot-settings",
    type=str,
    default="default",
    choices=sorted(lc_plot_settings_map),
    help="Named light-curve plot settings from lc_plot_settings.py (default: default).",
)


parser.add_argument(
    "--use_ul",
    action="store_true",
    help="Include upper-limit (UL) rows in the fit (default: drop UL rows).",
)
parser.add_argument(
    "--hide-z-text",
    action="store_true",
    help="Omit the textbox listing fitted parameter values on the light-curve plot.",
)
parser.add_argument(
    "--overweight_errors",
    action="store_true",
    help="Floor each flux error at 10%% of its flux; leave larger errors unchanged.",
)
parser.add_argument(
    "--fit_sigma_sys",
    action="store_true",
    help=(
        "Fit a fractional systematic error logsigsys = log10(sigma_sys), added in "
        "quadrature to every detection's FluxErrs (after the --overweight_errors "
        "floor, if set). Prefer without --overweight_errors so the floor is fitted "
        "rather than fixed. Upper limits are unchanged."
    ),
)
parser.add_argument(
    "--sigma_sys_range",
    type=float,
    nargs=2,
    default=[-3.0, -0.5],
    metavar=("LOW", "HIGH"),
    help="Uniform prior bounds on logsigsys (default: -3.0 -0.5, i.e. 0.1%%–32%%).",
)
parser.add_argument(
    "--fit_host_extinction",
    action="store_true",
    help=(
        "Fit host-galaxy V-band extinction A_V (Pei 1992 SMC). Without this flag "
        "A_V is removed from the prior set (no host extinction). Overrides any "
        "A_V entry in the named prior set."
    ),
)
parser.add_argument(
    "--A_V_range",
    type=float,
    nargs=2,
    default=[0.0, 2.0],
    metavar=("LOW", "HIGH"),
    help="Uniform prior bounds on A_V when --fit_host_extinction is set (default: 0 2).",
)
parser.add_argument(
    "--fit_host_flux",
    action="store_true",
    help=(
        "Fit a constant optical host flux logFhost = log10(Fhost/mJy), added in "
        "the optical frequency window after host extinction. Without this flag "
        "logFhost is removed from the prior set. Overrides any logFhost entry in "
        "the named prior set."
    ),
)
parser.add_argument(
    "--logFhost_range",
    type=float,
    nargs=2,
    default=[-5.0, -2.0],
    metavar=("LOW", "HIGH"),
    help=(
        "Uniform prior bounds on logFhost when --fit_host_flux is set "
        "(default: -5 -2, i.e. 0.01–10 uJy)."
    ),
)
args = parser.parse_args()


def _require_ordered_range(flag_name, bounds):
    low, high = bounds
    if not (low < high):
        parser.error(f"{flag_name} requires LOW < HIGH (got {low} {high})")


if args.fit_sigma_sys:
    _require_ordered_range("--sigma_sys_range", args.sigma_sys_range)
if args.fit_host_extinction:
    _require_ordered_range("--A_V_range", args.A_V_range)
if args.fit_host_flux:
    _require_ordered_range("--logFhost_range", args.logFhost_range)
set_afterglow_library(args.library)

np.random.seed(12)

# read obs csv
file = args.obsfile

# Set up the output directory and logging
obsfile_name = os.path.basename(args.obsfile)
target_name = obsfile_name.split("_", 1)[0].split(".", 1)[0]
output_root = "/mnt/growth_new/sameer/grb_investigation/output"
base_prefix = f"multinest_{args.library}_{target_name}_{args.jetType}"

os.makedirs(output_root, exist_ok=True)
if args.label:
    basedir = os.path.join(output_root, f"{base_prefix}_{args.label}")
else:
    existing_indices = []
    for dirname in os.listdir(output_root):
        match = re.fullmatch(rf"{re.escape(base_prefix)}_(\d+)", dirname)
        if match:
            existing_indices.append(int(match.group(1)))

    next_index = max(existing_indices, default=0) + 1
    basedir = os.path.join(output_root, f"{base_prefix}_{next_index:03d}")
os.makedirs(basedir, exist_ok=True)
outputfiles_basename = basedir + f"/multinest_"
# Configure basic logging to console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"{outputfiles_basename}.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

logger.info(f"Commandline: {' '.join(sys.argv)}")
logger.info("Afterglow library: %s", args.library)
logger.info("Vegas jet spreading: %s", args.spreading)
logger.info("Vegas inverse Compton cooling (ssc): %s", args.ssc)
logger.info("Vegas Klein-Nishina corrections (kn): %s", args.kn)
logger.info("Vegas reverse shock (rvs): %s", args.rvs or args.rvs_ssc)
logger.info("Vegas reverse-shock SSC (rvs_ssc): %s", args.rvs_ssc)
logger.info("Vegas reverse-shock KN (rvs_kn): %s", args.rvs_kn)
logger.info("Vegas engine duration tau: %s s", args.tau)
logger.info(
    "Vegas resolutions (phi, theta, t): %s",
    tuple(args.resolutions) if args.resolutions is not None else "default",
)

# setup for the params
"""
# Tophat
priors_uniform = {
    "loge0": {"low": 53, "high": 54},
    "logepsb": {"low": -3, "high": -1.8},
    "logepse": {"low": -1.3, "high": -0.8},
    "logn0": {"low": -1.8, "high": 2.0},
    "logthc": {"low": -3.0, "high": -0.5},  # radians
    "logthv": {"low": -5, "high": -0.5},  # radians
    "p": {"low": 2.01, "high": 2.2},
    "s": {"low": 2, "high": 2},
    "loglf": {"low": 3.0, "high": 3.0},
    "logA": {"low": 0.0, "high": 0.0}, # 
}

# Powerlaw
priors_uniform = {
    "loge0": {"low": 53, "high": 55},
    "logepsb": {"low": -8, "high": -1},
    "logepse": {"low": -1.5, "high": -0.8},
    "logn0": {"low": -2.0, "high": 0.0},
    "logthc": {"low": -3.0, "high": -0.5},  # radians
    "logthv": {"low": -5, "high": -0.5},  # radians
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1, "high": 8},
    "loglf": {"low": 3.0, "high": 3.0},
    "logA": {"low": 0.0, "high": 0.0}, # 
}

2026-04-25 06:12:13,509 - INFO - logksi: {'low': -2.0, 'high': 1.0}
2026-04-25 06:12:13,509 - INFO - logepsb: {'low': -8, 'high': -1}
2026-04-25 06:12:13,509 - INFO - p: {'low': 2.01, 'high': 3.0}
2026-04-25 06:12:13,509 - INFO - logepse: {'low': -2, 'high': -0.5}
2026-04-25 06:12:13,509 - INFO - s: {'low': 0, 'high': 0}
2026-04-25 06:12:13,509 - INFO - logn0: {'low': -2.0, 'high': 0.0}
2026-04-25 06:12:13,509 - INFO - loglf: {'low': 1, 'high': 10}
2026-04-25 06:12:13,509 - INFO - logthc: {'low': -3.0, 'high': -0.5}
2026-04-25 06:12:13,509 - INFO - logA: {'low': 0.0, 'high': 0.0}

priors_uniform_dirty_fb = {
    "loge0": {"low": 48, "high": 55},
    "logepsb": {"low": -2, "high": -2},
    "logepse": {"low": -1.5, "high": -0.5},
    "logn0": {"low": -6.0, "high": 0.0},
    "logthc": {"low": -1.0, "high": 0},  # radians
    "logthv": {"low": -5, "high": -0.5},  # radians; omitted when --use-ksi
    "logksi": {
        "low": 0.0,
        "high": 1,
    },  # log10(theta_v/theta_c); only sampled with --use_ksi
    "p": {"low": 2.01, "high": 3.0},
    "s": {"low": 1, "high": 8},
    "loglf": {"low": 6, "high": 6},
    "logA": {"low": 0.0, "high": 0.0},  #
}

"""

# Select priors based on command-line argument. Default to generic if unknown.
lc_plot_settings = lc_plot_settings_map.get(
    args.lc_plot_settings, lc_plot_settings_default
)
priors_uniform = priors_map.get(args.priors, priors_generic)

if args.use_ksi:
    priors_uniform.pop("logthv", None)
else:
    priors_uniform.pop("logksi", None)
    priors_uniform.pop("ksi", None)

if args.fit_sigma_sys:
    low, high = args.sigma_sys_range
    priors_uniform["logsigsys"] = {"low": low, "high": high}
else:
    priors_uniform.pop("logsigsys", None)

if args.fit_host_extinction:
    low, high = args.A_V_range
    priors_uniform["A_V"] = {"low": low, "high": high}
else:
    priors_uniform.pop("A_V", None)

if args.fit_host_flux:
    low, high = args.logFhost_range
    priors_uniform["logFhost"] = {"low": low, "high": high}
else:
    priors_uniform.pop("logFhost", None)

if args.jetType != "powerlaw":
    priors_uniform["s"]["low"] = 0
    priors_uniform["s"]["high"] = 0

param_names = [
    key
    for key in priors_uniform.keys()
    if priors_uniform[key]["low"] != priors_uniform[key]["high"]
]
# param_names = ["loge0", "logepsb", "s", "logn0", "thc", "thv", "p"]
n_params = len(param_names)
param_names_math = {
    "loge0": r"$\log_{10}(E_{K,iso})$",
    "logepsb": r"$\log_{10}(\epsilon_{B})$",
    "logepse": r"$\log_{10}(\epsilon_{e})$",
    "logn0": r"$\log_{10}(n_0)$",
    "logthc": r"$\log_{10}(\theta_{c})$",
    "logthv": r"$\log_{10}(\theta_{v})$",
    "logksi": r"$\log_{10}(\xi)$",
    "ksi": r"$\xi$",
    "p": r"$p$",
    "s": r"$s$",
    "loglf": r"$\log_{10}(\Gamma_0)$",
    "logA": r"$\log_{10}(A)$",
    "k": r"$k$",
    "k_m": r"$k_m$",
    "A_V": r"$A_{V,\mathrm{host}}$",
    "logFhost": r"$\log_{10}(F_{\mathrm{host}}/\mathrm{mJy})$",
    "logsigsys": r"$\log_{10}(\sigma_{\mathrm{sys}})$",
}
param_names_display = [param_names_math[p] for p in param_names]
# param_names_greeks = [r"$\log_{10}(E_{K,iso})", r"$\log_{10}(\epsilon_{B})$",  r"$\log_{10}(\epsilon_{e})$", r"$\log_{10}(n0)$", r"$\theta_{c}$", r"$\theta_{v}$", r"$\Gamma_0$"]
## TODO
param_names_greeks = [
    r"$\log_{10}(E_{K,iso})$",
    r"$\log_{10}(\epsilon_{B})$",
    r"$\log_{10}(\epsilon_{e})$",
    r"$\theta_{c}$",
    r"$\theta_{v}$",
]
# param_names_greeks = [r"$\log_{10}(\epsilon_{B})$",  r"$\log_{10}(\epsilon_{e})$", r"$\theta_{c}$", r"$\theta_{v}$", r"$\Gamma_0$"]

band_weights = {"X-ray": 3, "radio": 3, "i": 2}
if not args.post_process_only and not args.plot_only:
    logger.info(f"######### Priors: #########")
    for key, value in priors_uniform.items():
        logger.info(f"{key}: {value}")
    logger.info(f"###########################")
    if args.fit_host_extinction:
        low, high = args.A_V_range
        logger.info(
            "Fitting host extinction A_V in [%.3f, %.3f] (Pei 1992 SMC)",
            low,
            high,
        )
    else:
        logger.info("Host extinction off (no A_V in prior)")
    if args.fit_host_flux:
        low, high = args.logFhost_range
        logger.info(
            "Fitting optical host flux logFhost in [%.3f, %.3f] "
            "(Fhost = 10^logFhost mJy)",
            low,
            high,
        )
    else:
        logger.info("Optical host flux off (no logFhost in prior)")
    if args.fit_sigma_sys:
        low, high = args.sigma_sys_range
        logger.info(
            "Fitting fractional systematic logsigsys in [%.3f, %.3f] "
            "(sigma_sys = 10^logsigsys, added in quadrature to detection FluxErrs)",
            low,
            high,
        )
        if args.overweight_errors:
            logger.warning(
                "--fit_sigma_sys with --overweight_errors: the 10%% floor is applied "
                "first, then sigma_sys is added in quadrature. Prefer omitting "
                "--overweight_errors so the systematic is fully free."
            )

    (
        obs_time,
        obs_nu,
        obs_flux,
        obs_flux_err,
        obs_ul,
        sigma_ln,
        det_lognorm,
        sigma_ul,
        err,
        logdet,
        obs_weights,
    ) = load_observations(
        file,
        use_ul=args.use_ul,
        overweight_errors=args.overweight_errors,
        use_band_weights=args.use_band_weights,
        equal_band_weights=args.equal_band_weights,
        band_weights=band_weights,
    )

    maxllh = -1e6
    logger.info(f"Starting MultiNest run with {n_params} parameters: {param_names}.")
    result = None
    try:
        result = pymultinest.run(
            log_likelihood_redback,
            log_prior,
            n_params,
            outputfiles_basename=outputfiles_basename,
            n_live_points=args.livepoints,
            sampling_efficiency=0.8,
            evidence_tolerance=0.3,
            importance_nested_sampling=True,
            resume=False,
            verbose=True,
        )
        logger.info(f"Finished MultiNest run. Process {rank}.")
    except Exception as e:
        logger.error(f"Caught exception in multicast run! {e}")
        raise

if rank != 0:
    sys.exit(0)

plot_data_path = os.path.join(basedir, PLOT_DATA_FILENAME)
if args.plot_only:
    if not os.path.isfile(plot_data_path):
        raise FileNotFoundError(
            f"Plot data file not found: {plot_data_path}. "
            "Run a fit or --post_process_only first so the model curves are saved."
        )
    logger.info("Loading plot data from %s", plot_data_path)
    draw_figures(basedir, load_plot_data(plot_data_path))
    sys.exit(0)

if rank == 0:  # Only one process does the analysis
    logger.info(f"Process {rank}: Analyzing results.")
    time.sleep(3)  # artificial barrier
    # comm.Barrier() # All processes will wait here until every process reaches this point
    print(f"Process {rank}: Finished pre-barrier work, entering barrier.")

    # Create an Analyzer object
    analyzer = analyse.Analyzer(n_params, outputfiles_basename=outputfiles_basename)

    # Get the Bayesian evidence
    # logZ = analyzer.get_log_evidence()        # ln(Z)
    # logZ_err = analyzer.get_log_evidence_err()
    stats = analyzer.get_stats()
    logger.info(f"stats={stats}")
    lnZ = stats["nested importance sampling global log-evidence"]
    lnZErr = stats["nested importance sampling global log-evidence error"]
    # calculate Bayesian Information Criterion (BIC) used for comparing models
    # Determine number of observations: use obs_flux if available, otherwise count CSV lines

    try:
        num_obs = len(pd.read_csv(args.obsfile)) - 1
    except Exception:
        num_obs = 1
        logger.warning(
            f"obs_flux was None or empty; using line count from CSV: num_obs={num_obs}"
        )

    bic = astropy.stats.bayesian_info_criterion(lnZ, n_params, num_obs)
    logger.info(
        f"lnZ={lnZ:.4f} lnZErr={lnZErr:.4f}, n_params={n_params:.4f}, num_obs={num_obs}, BIC={bic:.4f}"
    )

    # Get the best-fit parameters (highest likelihood point)
    bestfit_params = analyzer.get_best_fit()

    # Print the best-fit parameters
    params_str = ", ".join(
        f"{param}={bestfit_params['parameters'][i]:.8f}"
        for i, param in enumerate(param_names)
    )
    logger.info(f"Best-fit parameters: {params_str}")
    json.dump(
        bestfit_params["parameters"], open(outputfiles_basename + "params.json", "w")
    )

    # corner plot
    logger.info("Making corner plot")
    equal_weighted = analyzer.get_equal_weighted_posterior()
    flat_samples = equal_weighted[:, :-1]
    sample_lnL = equal_weighted[:, -1]
    medians = np.median(flat_samples, axis=0)

    covariance = np.cov(flat_samples, rowvar=False)
    sigma = np.sqrt(np.diagonal(covariance))
    lower_bounds = medians - 3 * sigma
    upper_bounds = medians + 3 * sigma
    relative_sigma = np.abs(sigma / medians)
    sig3_flat_samples = flat_samples[
        np.all((flat_samples >= lower_bounds) & (flat_samples <= upper_bounds), axis=1)
    ]

    logger.info(
        f"Total flat samples from eq weighted posterior: {len(flat_samples)}, total sigma3 smaples: {len(sig3_flat_samples)}"
    )
    # corner
    fig = corner.corner(
        flat_samples,
        labels=param_names_display,
        show_titles=True,
        title_fmt=".2f",
        truths=medians,
        title_kwargs={"fontsize": 24},
        # add smooth
        smooth=2,
        quantiles=[0.16, 0.5, 0.84],
        label_kwargs={"fontsize": 24},
        labelpad=0.1,
        hist_kwargs={"density": True, "alpha": 0.5},
    )
    # Hack to strip off the label from axis title
    for ax in fig.axes:
        title = ax.get_title()
        if title:
            t = ax.title
            fontsize = t.get_fontsize()
            title = re.sub(r".*?=\s*", "", title)
            ax.set_title(title, fontsize=fontsize)
        ax.tick_params(axis="both", labelsize=16)

    # save the figure
    corner_plot_file = basedir + "/multinest_corner.pdf"
    logger.info(f"Saving corner plot: {corner_plot_file}")
    plt.savefig(
        corner_plot_file,
        dpi=300,
        format="pdf",
        bbox_inches="tight",
    )
    corner_plot_file = basedir + "/multinest_corner.png"
    logger.info(f"Saving corner plot: {corner_plot_file}")
    plt.savefig(
        corner_plot_file,
        dpi=300,
        format="png",
        bbox_inches="tight",
    )

    # light curve fitting plot
    logger.info(f"Creating lightcurve plot")
    median_params = {}
    median_params["jetType"] = args.jetType
    median_params["z"] = args.redshift
    median_params["spreading"] = int(args.spreading)
    median_params["ssc"] = int(args.ssc)
    median_params["kn"] = int(args.kn)
    median_params["rvs"] = int(args.rvs)
    median_params["rvs_ssc"] = int(args.rvs_ssc)
    median_params["rvs_kn"] = int(args.rvs_kn)
    median_params["tau"] = float(args.tau)
    if args.resolutions is not None:
        median_params["resolutions"] = tuple(float(x) for x in args.resolutions)
    median_params["use_ul"] = int(args.use_ul)
    # params['logepse']=-1
    # params['loglf']=np.log10(200.0)
    for key, value in priors_uniform.items():
        if value["low"] == value["high"]:
            median_params[key] = value["low"]
    logger.info(format_dict_table(median_params, "Fixed parameters"))
    for i, value in enumerate(medians):
        median_params[param_names[i]] = value
    rel_sigma_params = {}
    for i, value in enumerate(relative_sigma):
        rel_sigma_params[param_names[i]] = value
    constraint_info = analyze_parameter_constraints(
        flat_samples, sample_lnL, param_names, priors_uniform
    )
    logger.info(
        "Inferred parameters:\n%s",
        format_parameters_table(
            median_params,
            rel_sigma_params,
            priors_uniform,
            constraint_info=constraint_info,
        ),
    )

    median_plot_params = params_for_jetsimpy_model(median_params)
    lc_config_path = os.path.join(basedir, LC_PLOT_CONFIG_FILENAME)
    write_lc_plot_config(
        lc_config_path,
        build_lc_plot_config(
            median_plot_params,
            args.fullobsfile,
            library=args.library,
            outdir=basedir,
            lc_plot_settings=args.lc_plot_settings,
            hide_z_text=args.hide_z_text,
            meta={
                "label": args.label,
                "parameter_source": "median",
                "obsfile": args.obsfile,
                "jetType": args.jetType,
                "use_ksi": bool(args.use_ksi),
                "spreading": bool(args.spreading),
                "ssc": bool(args.ssc),
                "kn": bool(args.kn),
                "rvs": bool(args.rvs),
                "rvs_ssc": bool(args.rvs_ssc),
                "rvs_kn": bool(args.rvs_kn),
                "tau": float(args.tau),
                "resolutions": (
                    list(args.resolutions) if args.resolutions is not None else None
                ),
                "use_ul": bool(args.use_ul),
                "priors": args.priors,
                "log_evidence": float(lnZ),
                "log_evidence_err": float(lnZErr),
            },
        ),
    )
    logger.info("Wrote light-curve plot config: %s", lc_config_path)

    sig3_params = []
    # for i in np.random.randint(len(sig3_flat_samples), size=50):
    # for sample in len(flat_samples):
    for i in np.random.randint(len(flat_samples), size=100):
        # sample = sig3_flat_samples[i]
        sample = flat_samples[i]
        params = {}
        params["jetType"] = args.jetType
        params["z"] = args.redshift
        params["spreading"] = int(args.spreading)
        params["ssc"] = int(args.ssc)
        params["kn"] = int(args.kn)
        params["rvs"] = int(args.rvs)
        params["rvs_ssc"] = int(args.rvs_ssc)
        params["rvs_kn"] = int(args.rvs_kn)
        params["tau"] = float(args.tau)
        if args.resolutions is not None:
            params["resolutions"] = tuple(float(x) for x in args.resolutions)
        params["use_ul"] = int(args.use_ul)
        # params['logepse']=-1
        # params['loglf']=np.log10(200.0)
        for j, value in enumerate(sample):
            params[param_names[j]] = value
        for key, value in priors_uniform.items():
            if value["low"] == value["high"]:
                params[key] = value["low"]
        sig3_params.append(params_for_jetsimpy_model(params))
    logger.info(f"3 Sigma parameters: {sig3_params[:10]}")

    logger.info("Evaluating model curves for plotting from median parameters")
    plot_data = compute_plot_data(
        median_plot_params,
        sig3_params,
        args.fullobsfile,
        lc_plot_settings["xlim"],
        library=args.library,
    )
    save_plot_data(plot_data_path, plot_data)
    logger.info("Saved plot data to %s", plot_data_path)

    draw_figures(basedir, plot_data)

    bestfit_model_params = dict(median_params)
    for i, value in enumerate(bestfit_params["parameters"]):
        bestfit_model_params[param_names[i]] = value
    bestfit_plot_params = params_for_jetsimpy_model(bestfit_model_params)
    bestfit_lc_config_path = os.path.join(basedir, "lc_plot_config_bestfit.json")
    write_lc_plot_config(
        bestfit_lc_config_path,
        build_lc_plot_config(
            bestfit_plot_params,
            args.fullobsfile,
            library=args.library,
            outdir=basedir,
            lc_plot_settings=args.lc_plot_settings,
            name_suffix="bestfit",
            hide_z_text=args.hide_z_text,
            meta={
                "label": args.label,
                "parameter_source": "bestfit",
                "obsfile": args.obsfile,
                "jetType": args.jetType,
                "use_ksi": bool(args.use_ksi),
                "spreading": bool(args.spreading),
                "ssc": bool(args.ssc),
                "kn": bool(args.kn),
                "rvs": bool(args.rvs),
                "rvs_ssc": bool(args.rvs_ssc),
                "rvs_kn": bool(args.rvs_kn),
                "tau": float(args.tau),
                "resolutions": (
                    list(args.resolutions) if args.resolutions is not None else None
                ),
                "use_ul": bool(args.use_ul),
                "priors": args.priors,
                "log_evidence": float(lnZ),
                "log_evidence_err": float(lnZErr),
                "log_likelihood": float(bestfit_params["log_likelihood"]),
            },
        ),
    )
    logger.info("Wrote best-fit light-curve plot config: %s", bestfit_lc_config_path)

    logger.info("Evaluating model curves for plotting from best-fit parameters")
    bestfit_plot_data = compute_plot_data(
        bestfit_plot_params,
        sig3_params,
        args.fullobsfile,
        lc_plot_settings["xlim"],
        library=args.library,
    )
    draw_figures(
        basedir,
        bestfit_plot_data,
        name_suffix="bestfit",
        parameter_label="best-fit",
    )

    if args.alert:
        message = (
            f"Run is complete. maxllh={maxllh:.2f}. Please check the parameters:"
            + "\n"
            + params_str
        )
        Tele_alert(tele_token, chat_id, message)
