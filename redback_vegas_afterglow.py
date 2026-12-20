"""
Parameter estimation for a GRB afterglow from multiband flux densities.

The sampler, likelihood, and result object come from redback (bilby +
PyMultiNest underneath). The flux model is VegasAfterglow, evaluated through
afterglow_model with the same parameter names as multinest_afterglow_EP_cmlp.py.
Observer times in the CSV are seconds. They are stored on the redback transient
in days, which is the unit redback models use, and converted back to seconds
before calling Vegas.

Sample command:
    mpirun -n 24 python redback_vegas_afterglow.py --jetType tophat \\
        --livepoints 1000 --obsfile data/GRB260924A/GRB260924A_ext_jhk_XRT_fitting_ul.csv \\
        --fullobsfile data/GRB260924A/GRB260924A_ext_jhk_XRT_full.csv -z 3.51 \\
        --priors GRB260924A_wind --label wind --plot-spectrum --overweight_errors \\
        --spreading --use_ul
    Inverse Compton cooling and Klein-Nishina corrections are on by default.
    Pass --no-ssc or --no-kn to turn either off.
"""

import argparse
import copy
import json
import logging
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import astropy.stats
import bilby
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import redback
from astropy.cosmology import Planck15 as cosmo
from bilby.core.prior import DeltaFunction, Prior, Uniform
from mpi4py import MPI
from redback.constants import day_to_s
from redback.likelihoods import GaussianLikelihoodWithUpperLimits
from redback.result import RedbackResult
from scipy.special import erf

from afterglow_model import (
    PLOT_DATA_FILENAME,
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
from lc_plot_settings import lc_plot_settings_default, lc_plot_settings_map
from plot_afterglow_lc import (
    LC_PLOT_CONFIG_FILENAME,
    build_lc_plot_config,
    write_lc_plot_config,
)
from print_params import (
    analyze_parameter_constraints,
    format_dict_table,
    format_parameters_table,
)
from priors import priors_generic, priors_map

logger = logging.getLogger(__name__)

LLH_PENALTY = -1e100
RESULT_LABEL = "redback_vegas"
PREFERRED_OUTPUT_ROOT = "/mnt/growth_new/sameer/grb_investigation/output"

PARAM_LATEX = {
    "loge0": r"$\log_{10}(E_{K,iso})$",
    "logepsb": r"$\log_{10}(\epsilon_{B})$",
    "logepse": r"$\log_{10}(\epsilon_{e})$",
    "logn0": r"$\log_{10}(n_0)$",
    "n0": r"$n_0$",
    "logthc": r"$\log_{10}(\theta_{c})$",
    "logthv": r"$\log_{10}(\theta_{v})$",
    "thc": r"$\theta_{c}$",
    "thv": r"$\theta_{v}$",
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


class UniformCosine(Prior):
    """Uniform in cos(theta), matching the thc/thv transform in the MultiNest script."""

    def rescale(self, val):
        cos_min = np.cos(self.minimum)
        cos_max = np.cos(self.maximum)
        return np.arccos(cos_min - np.asarray(val, dtype=float) * (cos_min - cos_max))

    def ln_prob(self, val):
        val = np.atleast_1d(np.asarray(val, dtype=float))
        norm = np.cos(self.minimum) - np.cos(self.maximum)
        pdf = np.sin(val) / norm
        inside = (val >= self.minimum) & (val <= self.maximum) & (pdf > 0)
        ln = np.full(val.shape, -np.inf)
        ln[inside] = np.log(pdf[inside])
        return ln if ln.size != 1 else float(ln[0])


class BandWeightedVegasLikelihood(GaussianLikelihoodWithUpperLimits):
    """redback Gaussian likelihood, with optional per-point weights.

    Detections follow GaussianLikelihood. Upper limits follow
    GaussianLikelihoodWithUpperLimits at the default 3-sigma limit. Weights
    multiply each point's log-likelihood term. Leave them at 1 to recover
    redback's unweighted likelihood.
    """

    def __init__(self, *args, weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        if weights is None:
            self.weights = np.ones(self.n, dtype=float)
        else:
            self.weights = np.asarray(weights, dtype=float)
            if self.weights.shape != (self.n,):
                raise ValueError("weights must have one value per observation")

    def log_likelihood(self) -> float:
        try:
            predicted = np.asarray(self.model_output, dtype=float).reshape(-1)
        except Exception as exc:
            logger.warning("Vegas model failed (%s); returning penalty llh", exc)
            return LLH_PENALTY
        if predicted.size != self.n or not np.all(np.isfinite(predicted)):
            return LLH_PENALTY

        total = 0.0
        if np.any(self.detections):
            residual = self.y[self.detections] - predicted[self.detections]
            sigma = self.sigma[self.detections]
            terms = -0.5 * (residual / sigma) ** 2 - 0.5 * np.log(
                2.0 * np.pi * sigma**2
            )
            total += float(np.sum(terms * self.weights[self.detections]))
        if np.any(self.upper_limits):
            observed = self.y[self.upper_limits]
            sigma_measurement = observed / self.get_upper_limit_sigma_values()
            standardized = (observed - predicted[self.upper_limits]) / sigma_measurement
            cdf = 0.5 * (1.0 + erf(standardized / np.sqrt(2.0)))
            cdf = np.clip(cdf, 1e-30, 1.0 - 1e-30)
            total += float(np.sum(np.log(cdf) * self.weights[self.upper_limits]))
        if not np.isfinite(total):
            return LLH_PENALTY
        return total


def build_obs_weights(filt_values, band_targets=None):
    """Per-observation weights so each band's cumulative weight matches the target."""
    filt_arr = np.asarray(filt_values, dtype=str)
    n_obs = len(filt_arr)
    if n_obs == 0:
        return np.array([], dtype=float)

    band_labels = np.array(filt_arr, copy=True)
    if band_targets is not None:
        sorted_keys = sorted(band_targets.keys(), key=len, reverse=True)
        for i, band in enumerate(filt_arr):
            for key in sorted_keys:
                if band.startswith(key):
                    band_labels[i] = key
                    break

    obs_weights = np.zeros(n_obs, dtype=float)
    unique_bands, counts = np.unique(band_labels, return_counts=True)
    for band_name, count in zip(unique_bands, counts):
        cumulative = (
            float(band_targets.get(band_name, 1.0)) if band_targets is not None else 1.0
        )
        obs_weights[band_labels == band_name] = cumulative / float(count)
    return obs_weights


def _ul_mask(column):
    return (
        column.astype(str).str.strip().str.upper().isin({"Y", "YES", "TRUE", "T", "1"})
    )


def load_observations(
    path,
    *,
    use_ul,
    overweight_errors,
    use_band_weights,
    equal_band_weights,
    band_weights,
):
    """Load the observation CSV used by the MultiNest script.

    Times are seconds, frequencies Hz, fluxes and errors mJy.
    """
    data = pd.read_csv(path)
    required = ["Times", "Freqs", "Fluxes", "FluxErrs"]
    if not all(col in data.columns for col in required):
        raise ValueError(f"Input CSV is missing required columns: {required}")

    if "UL" in data.columns:
        ul_rows = _ul_mask(data["UL"])
        if not use_ul:
            n_ul = int(ul_rows.sum())
            data = data.loc[~ul_rows]
            logger.info(
                "Dropped %d upper-limit rows (pass --use_ul to include them).", n_ul
            )
        else:
            logger.info("Including upper limits in the likelihood (--use_ul).")

    data = data[data["Fluxes"] > 0]
    if len(data) == 0:
        raise ValueError(f"No positive-flux rows in {path}")

    obs_time_s = data["Times"].to_numpy(dtype=float)
    obs_nu = data["Freqs"].to_numpy(dtype=float)
    obs_flux = data["Fluxes"].to_numpy(dtype=float)
    obs_flux_err = data["FluxErrs"].to_numpy(dtype=float)
    if "Filt" in data.columns:
        bands = data["Filt"].astype(str).to_numpy()
    else:
        bands = np.array([f"{nu:.6g}Hz" for nu in obs_nu])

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
        obs_ul = _ul_mask(data["UL"]).to_numpy()
    else:
        obs_ul = np.zeros(len(obs_flux), dtype=bool)

    detections = ~obs_ul
    bad_det = detections & (~np.isfinite(obs_flux_err) | (obs_flux_err <= 0))
    if np.any(bad_det):
        raise ValueError(
            f"{int(bad_det.sum())} detections have non-positive or non-finite FluxErrs"
        )
    # Upper-limit rows use F_lim/3 inside redback, but the likelihood still
    # requires a positive sigma array of the same length.
    obs_flux_err = np.where(
        obs_ul, np.maximum(obs_flux_err, obs_flux / 3.0), obs_flux_err
    )

    weights = np.ones(len(obs_flux), dtype=float)
    if use_band_weights and equal_band_weights:
        logger.warning(
            "Both --use_band_weights and --equal_band_weights are set; "
            "using the configured cumulative band weights."
        )
    if use_band_weights:
        weights = build_obs_weights(bands, band_targets=band_weights)
        logger.info(
            "Applied configured cumulative band weights: %s; total weight=%.3f",
            band_weights,
            np.sum(weights),
        )
    elif equal_band_weights:
        weights = build_obs_weights(bands, band_targets=None)
        logger.info(
            "Applied equal cumulative band weights (1 per band); total weight=%.3f",
            np.sum(weights),
        )

    logger.info(
        "Fitting %d points (%d detections, %d upper limits) from %s.",
        len(obs_flux),
        int(detections.sum()),
        int(obs_ul.sum()),
        path,
    )
    return obs_time_s, obs_nu, obs_flux, obs_flux_err, bands, detections, weights


def params_for_vegas(
    params,
    jet_type,
    redshift,
    spreading,
    ssc,
    kn,
    use_ksi,
    use_ul,
    rvs=False,
    rvs_ssc=False,
    rvs_kn=True,
    tau=1.0,
    resolutions=None,
):
    """Copy sampled parameters into the dict afterglow_model.model expects."""
    p = dict(params)
    p["jetType"] = jet_type
    p["z"] = redshift
    p["spreading"] = int(spreading)
    p["ssc"] = int(ssc)
    p["kn"] = int(kn)
    p["rvs"] = int(rvs)
    p["rvs_ssc"] = int(rvs_ssc)
    p["rvs_kn"] = int(rvs_kn)
    p["tau"] = float(tau)
    if resolutions is not None:
        p["resolutions"] = tuple(float(x) for x in resolutions)
    p["use_ul"] = int(use_ul)
    if use_ksi:
        if "logksi" in p:
            p["logthv"] = p.pop("logksi") + p["logthc"]
        elif "ksi" in p:
            p["logthv"] = np.log10(p.pop("ksi")) + p["logthc"]
        else:
            raise ValueError("logksi or ksi not in params")
    return p


def vegas_afterglow(time, **params):
    """Vegas flux density in mJy.

    ``time`` is in days, matching redback. ``frequency`` is in Hz and must have
    one value per time. Sampled parameters use the same names as priors.py.
    """
    frequency = np.asarray(params.pop("frequency"), dtype=float)
    jet_type = params.pop("jetType")
    redshift = float(params.pop("redshift"))
    spreading = params.pop("spreading")
    ssc = params.pop("ssc")
    kn = params.pop("kn")
    rvs = params.pop("rvs", False)
    rvs_ssc = params.pop("rvs_ssc", False)
    rvs_kn = params.pop("rvs_kn", True)
    tau = params.pop("tau", 1.0)
    resolutions = params.pop("resolutions", None)
    use_ksi = bool(params.pop("use_ksi"))
    use_ul = bool(params.pop("use_ul"))
    params.pop("output_format", None)
    physical = params_for_vegas(
        params,
        jet_type,
        redshift,
        spreading,
        ssc,
        kn,
        use_ksi,
        use_ul,
        rvs=rvs,
        rvs_ssc=rvs_ssc,
        rvs_kn=rvs_kn,
        tau=tau,
        resolutions=resolutions,
    )
    time_s = np.asarray(time, dtype=float) * day_to_s
    try:
        flux = model(time_s, frequency, physical, library="vegas")
    except Exception as exc:
        logger.warning("Vegas evaluation failed (%s)", exc)
        return np.full(np.atleast_1d(time_s).shape, np.nan)
    return np.asarray(flux, dtype=float)


def priors_to_bilby(priors_uniform):
    """Map a priors.py uniform dictionary onto a bilby PriorDict."""
    prior = bilby.core.prior.PriorDict()
    for name, bounds in priors_uniform.items():
        low = float(bounds["low"])
        high = float(bounds["high"])
        latex = PARAM_LATEX.get(name, name)
        if low == high:
            prior[name] = DeltaFunction(peak=low, name=name, latex_label=latex)
        elif name in ("thc", "thv"):
            prior[name] = UniformCosine(
                minimum=low, maximum=high, name=name, latex_label=latex
            )
        else:
            prior[name] = Uniform(
                minimum=low, maximum=high, name=name, latex_label=latex
            )
    return prior


def prepare_priors(
    prior_name,
    jet_type,
    use_ksi,
    *,
    fit_host_extinction=False,
    A_V_range=(0.0, 2.0),
    fit_host_flux=False,
    logFhost_range=(-5.0, -2.0),
    fit_sigma_sys=False,
    sigma_sys_range=(-3.0, -0.5),
):
    if prior_name not in priors_map:
        logger.warning("Unknown prior set %r; using generic.", prior_name)
    priors_uniform = copy.deepcopy(priors_map.get(prior_name, priors_generic))
    if use_ksi:
        priors_uniform.pop("logthv", None)
        priors_uniform.pop("thv", None)
    else:
        priors_uniform.pop("logksi", None)
        priors_uniform.pop("ksi", None)
    if fit_sigma_sys:
        low, high = sigma_sys_range
        priors_uniform["logsigsys"] = {"low": low, "high": high}
    else:
        priors_uniform.pop("logsigsys", None)
    if fit_host_extinction:
        low, high = A_V_range
        priors_uniform["A_V"] = {"low": low, "high": high}
    else:
        priors_uniform.pop("A_V", None)
    if fit_host_flux:
        low, high = logFhost_range
        priors_uniform["logFhost"] = {"low": low, "high": high}
    else:
        priors_uniform.pop("logFhost", None)
    if jet_type != "powerlaw" and "s" in priors_uniform:
        priors_uniform["s"]["low"] = 0
        priors_uniform["s"]["high"] = 0
    return priors_uniform


def make_transient(name, time_days, flux, flux_err, frequency, bands, redshift):
    """redback transient in flux_density mode. Time is observer-frame days."""
    return redback.transient.Transient(
        name=name,
        data_mode="flux_density",
        time=np.asarray(time_days, dtype=float),
        flux_density=np.asarray(flux, dtype=float),
        flux_density_err=np.asarray(flux_err, dtype=float),
        frequency=np.asarray(frequency, dtype=float),
        bands=np.asarray(bands),
        redshift=float(redshift),
        active_bands="all",
        optical_data=True,
    )


def fixed_values(priors_uniform):
    return {
        name: float(bounds["low"])
        for name, bounds in priors_uniform.items()
        if bounds["low"] == bounds["high"]
    }


def output_directory(target_name, jet_type, label):
    try:
        os.makedirs(PREFERRED_OUTPUT_ROOT, exist_ok=True)
        root = PREFERRED_OUTPUT_ROOT
    except OSError as exc:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
        os.makedirs(root, exist_ok=True)
        logger.warning(
            "Using %s because %s is not writable (%s).",
            root,
            PREFERRED_OUTPUT_ROOT,
            exc,
        )

    base_prefix = f"redback_vegas_{target_name}_{jet_type}"
    if label:
        basedir = os.path.join(root, f"{base_prefix}_{label}")
    else:
        existing = []
        for dirname in os.listdir(root):
            match = re.fullmatch(rf"{re.escape(base_prefix)}_(\d+)", dirname)
            if match:
                existing.append(int(match.group(1)))
        basedir = os.path.join(
            root, f"{base_prefix}_{max(existing, default=0) + 1:03d}"
        )
    os.makedirs(basedir, exist_ok=True)
    return basedir


def configure_logging(basedir):
    log_path = os.path.join(basedir, "redback_vegas.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
        force=True,
    )


def draw_figures(
    basedir, plot_data, args, lc_plot_settings, name_suffix="", parameter_label="median"
):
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


def send_telegram(message):
    token = os.environ.get("Tele_GITbot_Token")
    chat_id = os.environ.get("Tele_Transient_chat_id")
    if not token or not chat_id:
        logger.warning(
            "Telegram alert requested but Tele_GITbot_Token or Tele_Transient_chat_id is unset."
        )
        return
    try:
        import requests

        url = (
            "https://api.telegram.org/bot"
            f"{token}/sendMessage?chat_id={chat_id}&text={message}"
        )
        logger.info("Telegram response: %s", requests.get(url, timeout=30).json())
    except Exception as exc:
        logger.warning("Error sending telegram message: %s", exc)


def multinest_evidence(basedir, n_params, result):
    """Prefer the importance-nested-sampling evidence written by PyMultiNest."""
    basename = os.path.join(basedir, f"pm_{RESULT_LABEL}") + os.sep
    try:
        import pymultinest.analyse as analyse

        stats = analyse.Analyzer(n_params, outputfiles_basename=basename).get_stats()
        logger.info("PyMultiNest stats=%s", stats)
        lnZ = stats["nested importance sampling global log-evidence"]
        lnZ_err = stats["nested importance sampling global log-evidence error"]
        return float(lnZ), float(lnZ_err)
    except Exception as exc:
        logger.warning(
            "Could not read importance-sampling evidence (%s); using bilby's log evidence.",
            exc,
        )
        return float(result.log_evidence), float(result.log_evidence_err)


def posterior_draws(result, n_draws, rng):
    posterior = result.posterior
    search = list(result.search_parameter_keys)
    if len(posterior) == 0:
        raise RuntimeError("Posterior is empty.")
    medians = posterior[search].median(axis=0)
    samples = posterior[search].to_numpy(dtype=float)
    covariance = np.atleast_2d(np.cov(samples, rowvar=False))
    sigma = np.sqrt(np.diagonal(covariance))
    replace = len(samples) < n_draws
    chosen = samples[rng.choice(len(samples), size=n_draws, replace=replace)]
    best_row = posterior.loc[posterior["log_likelihood"].idxmax()]
    return medians, sigma, chosen, best_row, search


def assemble_params(
    values,
    search_keys,
    fixed,
    jet_type,
    redshift,
    spreading,
    ssc,
    kn,
    use_ksi,
    use_ul,
    rvs=False,
    rvs_ssc=False,
    rvs_kn=True,
    tau=1.0,
    resolutions=None,
):
    params = dict(fixed)
    for key, value in zip(search_keys, values):
        params[key] = float(value)
    return params_for_vegas(
        params,
        jet_type,
        redshift,
        spreading,
        ssc,
        kn,
        use_ksi,
        use_ul,
        rvs=rvs,
        rvs_ssc=rvs_ssc,
        rvs_kn=rvs_kn,
        tau=tau,
        resolutions=resolutions,
    )


def write_corner(basedir, samples, labels, medians):
    import corner

    # redback's paper style sets this to "Computer Modern". Matplotlib's LaTeX
    # map only knows "Computer Modern Roman", so every label otherwise logs
    # "No LaTeX-compatible font found" and falls back to the same font.
    matplotlib.rcParams["font.serif"] = ["Computer Modern Roman"]
    matplotlib.rcParams["font.family"] = "serif"

    fig = corner.corner(
        samples,
        labels=labels,
        show_titles=True,
        title_fmt=".2f",
        truths=medians,
        title_kwargs={"fontsize": 24},
        smooth=2,
        quantiles=[0.16, 0.5, 0.84],
        label_kwargs={"fontsize": 24},
        labelpad=0.1,
        hist_kwargs={"density": True, "alpha": 0.5},
    )
    for ax in fig.axes:
        title = ax.get_title()
        if title:
            fontsize = ax.title.get_fontsize()
            ax.set_title(re.sub(r".*?=\s*", "", title), fontsize=fontsize)
        ax.tick_params(axis="both", labelsize=16)
    for ext in ("pdf", "png"):
        path = os.path.join(basedir, f"redback_vegas_corner.{ext}")
        logger.info("Saving corner plot: %s", path)
        fig.savefig(path, dpi=300, format=ext, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Fit a VegasAfterglow model to multiband GRB observations with "
            "redback's Gaussian likelihood and PyMultiNest."
        )
    )
    parser.add_argument("--jetType", type=str, default="tophat")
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
            "Use --no-rvs to leave it off (default)."
        ),
    )
    parser.add_argument(
        "--rvs-ssc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable reverse-shock synchrotron self-Compton "
            "(implies --rvs). Off by default."
        ),
    )
    parser.add_argument(
        "--rvs-kn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Klein-Nishina corrections for reverse-shock SSC (default on). "
            "Use --no-rvs-kn for Thomson RS SSC."
        ),
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=1.0,
        help="Central-engine duration [s] for VegasAfterglow (default: 1).",
    )
    parser.add_argument(
        "--resolutions",
        type=float,
        nargs=3,
        default=None,
        metavar=("PHI", "THETA", "T"),
        help=(
            "VegasAfterglow grid resolution (phi_ppd, theta_ppd, t_ppd); "
            "larger = finer. Default denser when --rvs is set. "
            "Example: --resolutions 0.06 0.5 10"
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
            "Skip sampling. Recompute plot data from the posterior of a "
            "previous run, then draw the figures."
        ),
    )
    run_mode.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip sampling and model evaluation. Draw figures from saved plot data.",
    )
    parser.add_argument(
        "--use_band_weights",
        action="store_true",
        help="Weight residuals so each configured band has a fixed cumulative weight.",
    )
    parser.add_argument(
        "--equal_band_weights",
        action="store_true",
        help="Set the cumulative weight to 1 for each observed band.",
    )
    parser.add_argument(
        "--use_ksi",
        action="store_true",
        help=(
            "Sample log10(xi) with xi = theta_v/theta_c instead of log10(theta_v); "
            "theta_v is set to xi * theta_c."
        ),
    )
    parser.add_argument("-z", "--redshift", type=float, default=0.0, help="redshift")
    parser.add_argument(
        "--plot-residuals",
        type=str,
        default="",
        help=(
            "Comma-separated filter names (Filt column) for residual plots, "
            'e.g. "g,r,i". Ignored if empty.'
        ),
    )
    parser.add_argument(
        "--plot-spectrum",
        action="store_true",
        help="Plot the modeled spectrum and characteristic frequencies.",
    )
    parser.add_argument(
        "--plot-break-frequencies",
        action="store_true",
        help="Plot the evolution of the synchrotron break frequencies.",
    )
    parser.add_argument(
        "--priors",
        type=str,
        default="generic",
        help="Named prior set from priors.py (default: generic).",
    )
    parser.add_argument(
        "--lc-plot-settings",
        type=str,
        default="default",
        choices=sorted(lc_plot_settings_map),
        help="Named light-curve plot settings from lc_plot_settings.py.",
    )
    parser.add_argument(
        "--use_ul",
        action="store_true",
        help="Include upper-limit (UL) rows in the fit (default: drop UL rows).",
    )
    parser.add_argument(
        "--hide-z-text",
        action="store_true",
        help="Omit the fitted-parameter text box on the light-curve plot.",
    )
    parser.add_argument(
        "--overweight_errors",
        action="store_true",
        help="Floor each flux error at 10%% of its flux.",
    )
    parser.add_argument(
        "--fit_sigma_sys",
        action="store_true",
        help=(
            "Fit fractional systematic logsigsys = log10(sigma_sys), added in "
            "quadrature to detection FluxErrs."
        ),
    )
    parser.add_argument(
        "--sigma_sys_range",
        type=float,
        nargs=2,
        default=[-3.0, -0.5],
        metavar=("LOW", "HIGH"),
        help="Uniform prior bounds on logsigsys (default: -3.0 -0.5).",
    )
    parser.add_argument(
        "--fit_host_extinction",
        action="store_true",
        help=(
            "Fit host-galaxy A_V (Pei 1992 SMC). Without this flag A_V is "
            "removed from the prior set."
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
            "Fit constant optical host flux logFhost. Without this flag "
            "logFhost is removed from the prior set."
        ),
    )
    parser.add_argument(
        "--logFhost_range",
        type=float,
        nargs=2,
        default=[-5.0, -2.0],
        metavar=("LOW", "HIGH"),
        help="Uniform prior bounds on logFhost when --fit_host_flux is set (default: -5 -2).",
    )
    args = parser.parse_args(argv)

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
    return args


def run_pymultinest(
    likelihood, priors, outdir, label, meta_data, livepoints, sampling_efficiency, evidence_tolerance
):
    """Run PyMultiNest on every MPI rank and return before any posterior analysis."""
    from bilby.core.sampler import get_sampler_class
    from bilby.core.utils import command_line_args

    command_line_args.clean = True
    priors.fill_priors(likelihood)
    likelihood.label = label
    likelihood.outdir = outdir
    run_meta = dict(meta_data)
    run_meta["likelihood"] = likelihood.meta_data

    sampler = get_sampler_class("pymultinest")(
        likelihood,
        priors=priors,
        outdir=outdir,
        label=label,
        meta_data=run_meta,
        use_ratio=False,
        plot=False,
        result_class=RedbackResult,
        soft_init=True,
        temporary_directory=False,
        nlive=livepoints,
        sampling_efficiency=sampling_efficiency,
        evidence_tolerance=evidence_tolerance,
        importance_nested_sampling=True,
        const_efficiency_mode=False,
        resume=False,
        verbose=True,
    )
    if sampler.cached_result is not None:
        return sampler.cached_result
    return sampler.run_sampler()


def main(argv=None):
    args = parse_args(argv)
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    set_afterglow_library("vegas")
    np.random.seed(12)
    rng = np.random.default_rng(12)

    obsfile_name = os.path.basename(args.obsfile)
    target_name = obsfile_name.split("_", 1)[0].split(".", 1)[0]
    basedir = output_directory(target_name, args.jetType, args.label)
    if rank == 0:
        configure_logging(basedir)
    else:
        logging.basicConfig(level=logging.WARNING, force=True)
    logger.info("Commandline: %s", " ".join(sys.argv))
    logger.info("Output directory: %s", basedir)
    logger.info("Afterglow library: vegas")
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
    logger.info(
        "Luminosity distance at z=%.4f: %.4f Mpc",
        args.redshift,
        cosmo.luminosity_distance(args.redshift).to("Mpc").value,
    )

    lc_plot_settings = lc_plot_settings_map.get(
        args.lc_plot_settings, lc_plot_settings_default
    )
    plot_data_path = os.path.join(basedir, PLOT_DATA_FILENAME)
    if args.plot_only:
        if rank != 0:
            return
        if not os.path.isfile(plot_data_path):
            raise FileNotFoundError(
                f"Plot data file not found: {plot_data_path}. "
                "Run a fit or --post_process_only first."
            )
        logger.info("Loading plot data from %s", plot_data_path)
        draw_figures(basedir, load_plot_data(plot_data_path), args, lc_plot_settings)
        return

    priors_uniform = prepare_priors(
        args.priors,
        args.jetType,
        args.use_ksi,
        fit_host_extinction=args.fit_host_extinction,
        A_V_range=args.A_V_range,
        fit_host_flux=args.fit_host_flux,
        logFhost_range=args.logFhost_range,
        fit_sigma_sys=args.fit_sigma_sys,
        sigma_sys_range=args.sigma_sys_range,
    )
    bilby_priors = priors_to_bilby(priors_uniform)
    fixed = fixed_values(priors_uniform)
    band_weights = {"X-ray": 3, "radio": 3, "i": 2}

    result_path = os.path.join(basedir, f"{RESULT_LABEL}_result.json")
    if args.post_process_only:
        if rank != 0:
            return
        if not os.path.isfile(result_path):
            raise FileNotFoundError(
                f"No saved result at {result_path}. Run a fit with the same --label first."
            )
        result = bilby.result.read_in_result(
            filename=result_path, result_class=RedbackResult
        )
    else:
        logger.info("Priors:")
        for key, value in priors_uniform.items():
            logger.info("%s: %s", key, value)
        if args.fit_host_extinction:
            logger.info(
                "Fitting host extinction A_V in [%.3f, %.3f] (Pei 1992 SMC)",
                *args.A_V_range,
            )
        else:
            logger.info("Host extinction off (no A_V in prior)")
        if args.fit_host_flux:
            logger.info(
                "Fitting optical host flux logFhost in [%.3f, %.3f]",
                *args.logFhost_range,
            )
        else:
            logger.info("Optical host flux off (no logFhost in prior)")
        if args.fit_sigma_sys:
            logger.info(
                "Fitting fractional systematic logsigsys in [%.3f, %.3f]",
                *args.sigma_sys_range,
            )

        obs_time_s, obs_nu, obs_flux, obs_flux_err, bands, detections, weights = (
            load_observations(
                args.obsfile,
                use_ul=args.use_ul,
                overweight_errors=args.overweight_errors,
                use_band_weights=args.use_band_weights,
                equal_band_weights=args.equal_band_weights,
                band_weights=band_weights,
            )
        )
        transient = make_transient(
            target_name,
            obs_time_s / day_to_s,
            obs_flux,
            obs_flux_err,
            obs_nu,
            bands,
            args.redshift,
        )
        x, _, y, y_err = transient.get_filtered_data()
        model_kwargs = redback.utils.check_kwargs_validity(
            {
                "frequency": np.asarray(transient.frequency, dtype=float),
                "output_format": "flux_density",
                "jetType": args.jetType,
                "redshift": args.redshift,
                "spreading": args.spreading,
                "ssc": args.ssc,
                "kn": args.kn,
                "rvs": args.rvs,
                "rvs_ssc": args.rvs_ssc,
                "rvs_kn": args.rvs_kn,
                "tau": args.tau,
                "resolutions": args.resolutions,
                "use_ksi": args.use_ksi,
                "use_ul": args.use_ul,
            }
        )
        likelihood = BandWeightedVegasLikelihood(
            x=x,
            y=y,
            sigma=y_err,
            function=vegas_afterglow,
            kwargs=model_kwargs,
            detections=detections,
            weights=weights,
            priors=bilby_priors,
        )
        test_sample = bilby_priors.sample()
        likelihood.parameters.update(test_sample)
        test_ll = likelihood.log_likelihood()
        logger.info("Likelihood at one prior draw: %.4f", test_ll)

        meta_data = dict(
            model="vegas_afterglow",
            transient_type="transient",
            name=transient.name,
            jetType=args.jetType,
            redshift=args.redshift,
            spreading=bool(args.spreading),
            ssc=bool(args.ssc),
            kn=bool(args.kn),
            rvs=bool(args.rvs),
            rvs_ssc=bool(args.rvs_ssc),
            rvs_kn=bool(args.rvs_kn),
            tau=float(args.tau),
            use_ksi=bool(args.use_ksi),
            use_ul=bool(args.use_ul),
            obsfile=os.path.abspath(args.obsfile),
            fullobsfile=os.path.abspath(args.fullobsfile),
            priors=args.priors,
            n_obs=int(len(y)),
        )
        logger.info(
            "Starting PyMultiNest through redback with %d live points.", args.livepoints
        )
        result = run_pymultinest(
            likelihood,
            bilby_priors,
            basedir,
            RESULT_LABEL,
            meta_data,
            args.livepoints,
            sampling_efficiency=0.8,
            evidence_tolerance=0.3,
        )
        if rank != 0:
            return
        if getattr(result, "_posterior", None) is None:
            result.samples_to_posterior(likelihood=likelihood, priors=bilby_priors)
        result.log_noise_evidence = likelihood.noise_log_likelihood()
        result.log_bayes_factor = result.log_evidence - result.log_noise_evidence
        result.save_to_file(overwrite=True, outdir=basedir)

    if rank != 0:
        return

    search = list(result.search_parameter_keys)
    n_params = len(search)
    lnZ, lnZ_err = multinest_evidence(basedir, n_params, result)
    n_obs = int((result.meta_data or {}).get("n_obs", 0))
    if n_obs <= 0:
        n_obs = max(len(pd.read_csv(args.obsfile)), 1)
    bic = astropy.stats.bayesian_info_criterion(lnZ, n_params, n_obs)
    logger.info(
        "lnZ=%.4f lnZErr=%.4f n_params=%d num_obs=%d BIC=%.4f",
        lnZ,
        lnZ_err,
        n_params,
        n_obs,
        bic,
    )

    medians, sigma, traces, best_row, search = posterior_draws(result, 100, rng)
    rel_sigma = np.abs(sigma / medians.to_numpy(dtype=float))
    labels = [PARAM_LATEX.get(name, name) for name in search]
    write_corner(
        basedir,
        result.posterior[search].to_numpy(dtype=float),
        labels,
        medians.to_numpy(),
    )

    logger.info(format_dict_table(fixed, "Fixed parameters"))
    median_values = medians.to_numpy(dtype=float)
    vegas_flag_kwargs = dict(
        rvs=args.rvs,
        rvs_ssc=args.rvs_ssc,
        rvs_kn=args.rvs_kn,
        tau=args.tau,
        resolutions=args.resolutions,
    )
    median_physical = assemble_params(
        median_values,
        search,
        fixed,
        args.jetType,
        args.redshift,
        args.spreading,
        args.ssc,
        args.kn,
        args.use_ksi,
        args.use_ul,
        **vegas_flag_kwargs,
    )
    rel_sigma_params = {name: float(value) for name, value in zip(search, rel_sigma)}
    posterior_samples = result.posterior[search].to_numpy(dtype=float)
    if "log_likelihood" in result.posterior.columns:
        posterior_lnL = result.posterior["log_likelihood"].to_numpy(dtype=float)
        constraint_info = analyze_parameter_constraints(
            posterior_samples, posterior_lnL, search, priors_uniform
        )
    else:
        constraint_info = None
    logger.info(
        "Inferred parameters:\n%s",
        format_parameters_table(
            median_physical,
            rel_sigma_params,
            priors_uniform,
            constraint_info=constraint_info,
        ),
    )
    best_values = [float(best_row[name]) for name in search]
    best_physical = assemble_params(
        best_values,
        search,
        fixed,
        args.jetType,
        args.redshift,
        args.spreading,
        args.ssc,
        args.kn,
        args.use_ksi,
        args.use_ul,
        **vegas_flag_kwargs,
    )
    with open(
        os.path.join(basedir, "redback_vegas_params.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "median": {
                    name: float(value) for name, value in zip(search, median_values)
                },
                "best_fit": {
                    name: float(value) for name, value in zip(search, best_values)
                },
                "log_likelihood": float(best_row["log_likelihood"]),
                "log_evidence": lnZ,
                "log_evidence_err": lnZ_err,
            },
            handle,
            indent=2,
        )

    lc_config_meta = {
        "label": args.label,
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
        "log_evidence_err": float(lnZ_err),
    }
    lc_config_path = os.path.join(basedir, LC_PLOT_CONFIG_FILENAME)
    write_lc_plot_config(
        lc_config_path,
        build_lc_plot_config(
            median_physical,
            args.fullobsfile,
            library="vegas",
            outdir=basedir,
            lc_plot_settings=args.lc_plot_settings,
            hide_z_text=args.hide_z_text,
            meta={**lc_config_meta, "parameter_source": "median"},
        ),
    )
    logger.info("Wrote light-curve plot config: %s", lc_config_path)
    bestfit_lc_config_path = os.path.join(basedir, "lc_plot_config_bestfit.json")
    write_lc_plot_config(
        bestfit_lc_config_path,
        build_lc_plot_config(
            best_physical,
            args.fullobsfile,
            library="vegas",
            outdir=basedir,
            lc_plot_settings=args.lc_plot_settings,
            name_suffix="bestfit",
            hide_z_text=args.hide_z_text,
            meta={
                **lc_config_meta,
                "parameter_source": "bestfit",
                "log_likelihood": float(best_row["log_likelihood"]),
            },
        ),
    )
    logger.info("Wrote best-fit light-curve plot config: %s", bestfit_lc_config_path)

    trace_params = [
        assemble_params(
            row,
            search,
            fixed,
            args.jetType,
            args.redshift,
            args.spreading,
            args.ssc,
            args.kn,
            args.use_ksi,
            args.use_ul,
            **vegas_flag_kwargs,
        )
        for row in traces
    ]
    logger.info("Evaluating model curves from the posterior median")
    plot_data = compute_plot_data(
        median_physical,
        trace_params,
        args.fullobsfile,
        lc_plot_settings["xlim"],
        library="vegas",
    )
    save_plot_data(plot_data_path, plot_data)
    draw_figures(basedir, plot_data, args, lc_plot_settings)

    logger.info("Evaluating model curves from the maximum-likelihood sample")
    best_plot = compute_plot_data(
        best_physical,
        trace_params,
        args.fullobsfile,
        lc_plot_settings["xlim"],
        library="vegas",
    )
    draw_figures(
        basedir,
        best_plot,
        args,
        lc_plot_settings,
        name_suffix="bestfit",
        parameter_label="best-fit",
    )

    if args.alert:
        fitted = ", ".join(
            f"{name}={value:.6g}" for name, value in zip(search, best_values)
        )
        send_telegram(
            f"Vegas/redback run finished. lnZ={lnZ:.2f}. Best-fit parameters:\n{fitted}"
        )


if __name__ == "__main__":
    main()
