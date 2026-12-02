#!/usr/bin/env python3
"""Rest-frame Fourier comparison of the five most energetic Fermi GRBs.

GRB 260924A is included with them. Its isotropic energy is the rest-frame
10 keV–10 MeV value measured for this burst, which places it second.

The sample is the five bursts in ``high_energy_grb.csv`` that Fermi detected
and that have the largest isotropic energies. Light curves are Fermi-GBM
CTIME, NaI detectors only, in the channels that lie fully inside 8–1000 keV.
The three detectors with the highest signal-to-noise are summed, skipping a
detector whose livetime collapses during the peak.

The power density spectrum is the Leahy periodogram of the background-
subtracted light curve. The white-noise level is 2 and is removed before the
fit. Frequencies are shifted to the source frame by (1 + z). The comparison
index is a single power law fit over the rest-frame band that every burst
actually measures.

The same light curves are then split in time. GRB 260924A is divided into the
two GBM emission episodes and into shorter slices of each episode, and every
burst is sliced the same way. The power-law index in a fixed rest-frame band
is what is compared across those slices.
"""

from __future__ import annotations

import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fourier_gbm"
OUT = ROOT / "results" / "fourier_gbm"
BASE = "https://heasarc.gsfc.nasa.gov/FTP/fermi/data/gbm/bursts"
EMIN_KEV = 8.0
EMAX_KEV = 1000.0
N_DETECTORS = 3
LIVE_FRAC_MIN = 0.50
BINS_PER_DECADE = 8

# Rest-frame band for every time slice. The low edge sits above 1/T of the
# shortest slice that is still fitted, and the high edge is filled in from
# the common band once that band is known.
EVOL_F_LOW = 0.20
MIN_FIT_BINS = 6
MIN_FIT_SPAN = 8.0
TARGET_REST_SLICE = 8.0
MIN_REST_SLICE = 6.0
MAX_SLICES = 6

# GBM Bayesian-block episodes of GRB 260924A, observer-frame seconds since
# the trigger. The 64 ms CTIME segment starts at the trigger, so the part of
# episode A before t = 0 is not in the Fourier transform.
EPISODES_260924A = (
    ("A", -8.16, 231.46),
    ("B", 331.81, 397.34),
)

# Spectral time bins of the joint GBM/LAT/BAT/XRT light curve, observer-frame
# seconds since the trigger. The quiescent gap between bins 5 and 6 is included.
SPECTRAL_BINS_260924A = (
    ("1", -11.6, 40.0),
    ("2", 40.0, 62.3),
    ("3", 62.3, 84.8),
    ("4", 84.8, 178.0),
    ("5", 178.0, 260.0),
    ("Q", 260.0, 328.0),
    ("6", 328.0, 390.0),
)

# Eiso is 10^52 erg, taken from high_energy_grb.csv. Redshifts are the same file.
BURSTS = [
    {"name": "221009A", "trigger": "bn221009553", "z": 0.1510, "eiso": 1500.00, "t90_cat": 600.00},
    {"name": "260924A", "trigger": "bn260924051", "z": 3.51, "eiso": 995.19, "t90_cat": 337.93},
    {"name": "190530A", "trigger": "bn190530430", "z": 0.9386, "eiso": 605.00, "t90_cat": 18.43},
    {"name": "090323", "trigger": "bn090323002", "z": 3.5832, "eiso": 581.00, "t90_cat": 135.17},
    {"name": "160625B", "trigger": "bn160625945", "z": 1.4060, "eiso": 510.10, "t90_cat": 454.67},
    {"name": "080916C", "trigger": "bn080916009", "z": 4.3500, "eiso": 371.24, "t90_cat": 62.98},
]
COLORS = {
    "221009A": "#000000",
    "260924A": "#882255",
    "190530A": "#D55E00",
    "090323": "#0072B2",
    "160625B": "#009E73",
    "080916C": "#CC79A7",
}


def _request(url, timeout=180):
    req = urllib.request.Request(url, headers={"User-Agent": "grb-fourier-comparison"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def _listing(url):
    html = _request(url, timeout=90).decode("utf-8", "replace")
    return re.findall(r'href="([^"?#/][^"?#]*)"', html)


def _latest(names):
    best = {}
    for name in names:
        match = re.search(r"_v(\d+)\.", name)
        if match is None:
            continue
        version = int(match.group(1))
        key = name.split("_")[2]
        if key not in best or version > best[key][0]:
            best[key] = (version, name)
    return [name for _, name in best.values()]


def download_burst(burst):
    year = "20" + burst["trigger"][2:4]
    page = f"{BASE}/{year}/{burst['trigger']}/current/"
    names = [
        name for name in _listing(page)
        if re.fullmatch(rf"glg_ctime_n[0-9ab]_{re.escape(burst['trigger'])}_v\d+\.pha", name)
    ]
    if not names:
        raise FileNotFoundError(f"No NaI CTIME files at {page}")
    dest_dir = DATA / burst["trigger"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    cached = sorted(dest_dir.glob(f"glg_ctime_n*_{burst['trigger']}_v*.pha"))
    if len(cached) >= 12:
        print(f"  {burst['name']}: using {len(cached)} CTIME files already on disk")
        return cached
    elsewhere = sorted((ROOT / "data" / f"GRB{burst['name']}" / "gbm").glob(
        f"glg_ctime_n*_{burst['trigger']}_v*.pha"
    ))
    if len(elsewhere) >= 12:
        print(f"  {burst['name']}: using {len(elsewhere)} CTIME files from data/GRB{burst['name']}/gbm")
        return elsewhere
    paths = []
    for name in _latest(names):
        dest = dest_dir / name
        paths.append(dest)
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        body = _request(page + name)
        if not body.startswith(b"SIMPLE"):
            raise RuntimeError(f"{name} is not a FITS file ({len(body)} bytes)")
        partial = dest.with_suffix(dest.suffix + ".part")
        partial.write_bytes(body)
        partial.replace(dest)
        print(f"  {burst['name']}: {name}  {len(body) / 1e6:.1f} MB")
    return paths


def read_detector(path):
    """Native CTIME rows for the channels lying fully inside 8–1000 keV."""
    with fits.open(path) as hdus:
        bounds = hdus["EBOUNDS"].data
        spectrum = hdus["SPECTRUM"].data
        header = hdus["SPECTRUM"].header
        trigger = float(header["TRIGTIME"])
        keep = (bounds["E_MIN"] >= EMIN_KEV - 1e-6) & (bounds["E_MAX"] <= EMAX_KEV + 1e-6)
        if not np.any(keep):
            keep = (bounds["E_MAX"] > EMIN_KEV) & (bounds["E_MIN"] < EMAX_KEV)
        energy = (float(bounds["E_MIN"][keep].min()), float(bounds["E_MAX"][keep].max()))
        t0 = np.asarray(spectrum["TIME"], float) - trigger
        t1 = np.asarray(spectrum["ENDTIME"], float) - trigger
        counts = np.asarray(spectrum["COUNTS"], float)[:, keep].sum(axis=1)
        exposure = np.asarray(spectrum["EXPOSURE"], float)
    order = np.argsort(t0)
    detector = path.name.split("_")[2]
    return {
        "detector": detector,
        "t0": t0[order],
        "t1": t1[order],
        "counts": counts[order],
        "exposure": exposure[order],
        "energy": energy,
    }


def high_resolution_slice(detector):
    """Contiguous 64 ms segment. CTIME is 256 ms outside the triggered interval."""
    width = np.round(detector["t1"] - detector["t0"], 4)
    fast = np.abs(width - 0.064) < 0.005
    if fast.sum() < 50:
        fast = np.abs(width - 0.256) < 0.02
        native = 0.256
    else:
        native = 0.064
    if fast.sum() < 50:
        raise RuntimeError(f"{detector['detector']}: no uniform CTIME segment")
    indices = np.flatnonzero(fast)
    breaks = np.where(np.diff(indices) > 1)[0]
    starts = np.r_[indices[0], indices[breaks + 1]]
    stops = np.r_[indices[breaks], indices[-1]]
    # The triggered segment is the one that contains the trigger, else the longest.
    chosen = None
    for start, stop in zip(starts, stops):
        if detector["t0"][start] <= 0.0 <= detector["t1"][stop]:
            chosen = (start, stop)
            break
    if chosen is None:
        lengths = stops - starts
        start = int(starts[np.argmax(lengths)])
        chosen = (start, int(stops[np.argmax(lengths)]))
    start, stop = chosen
    return start, stop + 1, native


def _poly_rate(time, rate, weight, order, evaluate):
    if order == 0 or len(time) < order + 3:
        return np.full_like(evaluate, np.average(rate, weights=weight), dtype=float)
    coefficient = np.polyfit(time, rate, order, w=weight)
    return np.polyval(coefficient, evaluate)


def fit_background(detector, start, stop):
    """Polynomial rate from pre-trigger bins, plus a post-burst anchor when it is quiet."""
    t0, t1 = detector["t0"], detector["t1"]
    counts, exposure = detector["counts"], detector["exposure"]
    mid = 0.5 * (t0 + t1)
    width = t1 - t0
    usable = (exposure > 0.5 * width) & (counts >= 0)
    before = usable & (mid < -20.0) & (mid > -250.0)
    if before.sum() < 20:
        before = usable & (mid < t0[start] - 5.0) & (mid > t0[start] - 400.0)
    if before.sum() < 10:
        raise RuntimeError(f"{detector['detector']}: not enough pre-trigger background")
    emission_end = float(t1[stop - 1])
    after = usable & (mid > emission_end + 30.0) & (mid < emission_end + 250.0)
    pre_rate = counts[before] / exposure[before]
    pre_level = float(np.median(pre_rate))
    if after.sum() >= 15:
        post_level = float(np.median(counts[after] / exposure[after]))
        if not (0.5 * pre_level <= post_level <= 2.0 * pre_level):
            after = np.zeros_like(after)
    use = before | after
    # One clip against a constant model, so a data glitch does not tilt the polynomial.
    rate = counts[use] / exposure[use]
    deviation = np.abs(rate - np.median(rate))
    scale = np.median(deviation) * 1.4826
    if scale > 0:
        use_index = np.flatnonzero(use)
        use_index = use_index[deviation < 5.0 * scale]
    else:
        use_index = np.flatnonzero(use)
    time = mid[use_index]
    rate = counts[use_index] / exposure[use_index]
    weight = np.sqrt(np.maximum(exposure[use_index], 1e-3))
    evaluate = mid[start:stop]
    order = 1 if (after.any() and len(time) >= 40) else 0
    model = _poly_rate(time, rate, weight, order, evaluate)
    if np.any(model <= 0) or np.max(model) > 3.0 * pre_level or np.min(model) < 0.4 * pre_level:
        order = 0
        model = _poly_rate(time, rate, weight, order, evaluate)
    return model, order, pre_level


def select_and_sum(detectors):
    """Sum the three highest-significance NaIs that stay live through the peak."""
    prepared = []
    for detector in detectors:
        try:
            start, stop, native = high_resolution_slice(detector)
            background, order, _ = fit_background(detector, start, stop)
        except RuntimeError as exc:
            print(f"  skipping {detector['detector']}: {exc}")
            continue
        counts = detector["counts"][start:stop]
        exposure = detector["exposure"][start:stop]
        mid = 0.5 * (detector["t0"][start:stop] + detector["t1"][start:stop])
        rate = np.divide(counts, exposure, out=np.zeros_like(counts), where=exposure > 0)
        net_rate = rate - background
        # Rank on a fixed 0–min(600 s, coverage) window so a later tail cannot hide the peak.
        rank = (mid >= -5.0) & (mid <= min(600.0, float(mid[-1])))
        net = float(np.sum(net_rate[rank] * exposure[rank]))
        variance = float(np.sum(counts[rank]))
        significance = net / np.sqrt(variance) if variance > 0 else -np.inf
        peak = net_rate > np.quantile(net_rate, 0.99)
        live = float(np.median(exposure[peak] / native))
        prepared.append({
            "detector": detector["detector"],
            "mid": mid,
            "net_rate": net_rate,
            "var_rate": np.divide(counts, exposure ** 2, out=np.zeros_like(counts), where=exposure > 0),
            "rate": rate,
            "background": background,
            "significance": significance,
            "live_fraction": live,
            "order": order,
            "native": native,
            "energy": detector["energy"],
            "saturated": live < LIVE_FRAC_MIN,
        })
    prepared.sort(key=lambda row: row["significance"], reverse=True)
    # Prefer detectors that stay above 70% livetime at the peak. GRB 221009A
    # drives every NaI into deadtime; the least-affected ones distort the
    # fast variability less than the ones with the most counts.
    healthy = [row for row in prepared if row["live_fraction"] >= 0.70 and row["significance"] > 0]
    deadtime = False
    if len(healthy) >= 2:
        chosen = healthy[:N_DETECTORS]
    else:
        deadtime = True
        usable = [row for row in prepared if not row["saturated"] and row["significance"] > 0]
        chosen = (usable or prepared)[:N_DETECTORS]
    if len(chosen) < 2:
        raise RuntimeError("Fewer than two usable NaI detectors")
    native = chosen[0]["native"]
    if any(row["native"] != native for row in chosen):
        raise RuntimeError("Selected detectors are not on the same time grid")
    reference = chosen[0]["mid"]
    for row in chosen[1:]:
        if len(row["mid"]) != len(reference) or np.max(np.abs(row["mid"] - reference)) > 1e-3:
            raise RuntimeError(f"{row['detector']} is not aligned with {chosen[0]['detector']}")
    summed = {
        "mid": reference,
        "dt": native,
        "net_rate": np.sum([row["net_rate"] for row in chosen], axis=0),
        "var_rate": np.sum([row["var_rate"] for row in chosen], axis=0),
        "rate": np.sum([row["rate"] for row in chosen], axis=0),
        "background": np.sum([row["background"] for row in chosen], axis=0),
        "detectors": [row["detector"] for row in chosen],
        "rejected_saturated": [row["detector"] for row in prepared if row["saturated"]],
        "live_fraction": min(row["live_fraction"] for row in chosen),
        "deadtime": deadtime,
        "background_order": max(row["order"] for row in chosen),
        "energy": chosen[0]["energy"],
        "ranking": [(row["detector"], row["significance"], row["live_fraction"]) for row in prepared],
    }
    return summed


def emission_window(summed):
    """Interval holding 5–95% of the net counts, extended to the pulse edges.

    A noise spike late in the CTIME segment must not stretch the window.
    The cumulative fluence sets the core, and the edges walk outward only
    while the 1 s net rate stays above the local noise.
    """
    dt = summed["dt"]
    net = summed["net_rate"]
    noise = np.sqrt(np.maximum(summed["var_rate"], 0.0))
    box = max(1, int(round(1.0 / dt)))
    kernel = np.ones(box) / box
    smooth = np.convolve(net, kernel, mode="same")
    smooth_noise = np.convolve(noise, kernel, mode="same") / np.sqrt(box)
    smooth_noise = np.maximum(smooth_noise, 1e-6)
    # Positive noise integrates to a fake tail and pushes the 95% point
    # hundreds of seconds past the burst. Only bins that clear 5 sigma count.
    significant = smooth > 5.0 * smooth_noise
    fluence = np.cumsum(np.where(significant, np.clip(net, 0.0, None), 0.0)) * dt
    total = float(fluence[-1])
    if total <= 0:
        raise RuntimeError("No net fluence")
    core_start = int(np.searchsorted(fluence, 0.05 * total))
    core_stop = int(np.searchsorted(fluence, 0.95 * total))
    above = smooth > 3.0 * smooth_noise
    start = core_start
    while start > 0 and above[start]:
        start -= 1
    stop = min(core_stop, len(net) - 1)
    while stop < len(net) - 1 and above[stop]:
        stop += 1
    pad = box
    start = max(0, start - pad)
    stop = min(len(net), stop + pad + 1)
    if stop - start < 4 * box:
        raise RuntimeError("Emission window is shorter than 4 s")
    return start, stop


def periodogram(summed, start, stop):
    dt = summed["dt"]
    net = summed["net_rate"][start:stop]
    var_rate = summed["var_rate"][start:stop]
    if np.any(~np.isfinite(net)) or np.any(var_rate < 0):
        raise RuntimeError("Non-finite light curve")
    counts_like = net * dt
    variance = var_rate * dt ** 2
    centered = counts_like - np.mean(counts_like)
    transform = np.fft.rfft(centered)
    sum_var = float(np.sum(variance))
    if sum_var <= 0:
        raise RuntimeError("Zero variance")
    # Drop the mean bin and the Nyquist bin. Leahy power of Poisson noise is 2.
    power = 2.0 * np.abs(transform[1:-1]) ** 2 / sum_var
    frequency = np.fft.rfftfreq(len(centered), dt)[1:-1]
    return frequency, power, sum_var


def log_rebin(frequency, power, bins_per_decade=BINS_PER_DECADE, min_modes=3):
    if len(frequency) < min_modes:
        raise RuntimeError("Periodogram is too short to rebin")
    log_start = np.log10(frequency[0])
    log_stop = np.log10(frequency[-1])
    edges = 10 ** np.arange(log_start, log_stop, 1.0 / bins_per_decade)
    if edges[-1] < frequency[-1]:
        edges = np.r_[edges, frequency[-1]]
    centres, means, errors, counts, lows, highs = [], [], [], [], [], []
    left = 0
    for right_edge in edges[1:]:
        right = int(np.searchsorted(frequency, right_edge, side="right"))
        if right - left < min_modes:
            continue
        chunk = power[left:right]
        mean = float(np.mean(chunk))
        centres.append(float(np.exp(np.mean(np.log(frequency[left:right])))))
        means.append(mean)
        errors.append(mean / np.sqrt(right - left))
        counts.append(right - left)
        lows.append(float(frequency[left]))
        highs.append(float(frequency[right - 1]))
        left = right
    if not centres:
        raise RuntimeError("Log rebin produced no bins")
    return {
        "f": np.asarray(centres),
        "f_lo": np.asarray(lows),
        "f_hi": np.asarray(highs),
        "P": np.asarray(means),
        "P_err": np.asarray(errors),
        "n": np.asarray(counts),
    }


def _powerlaw(log_f, norm, alpha, log_f0):
    return norm - alpha * (log_f - log_f0)


def fit_powerlaw(frequency, power_net, power_err):
    """Weighted fit of log10 P = c - alpha log10(f / f0). Returns alpha and the model."""
    usable = (power_net > 0) & (power_err > 0) & np.isfinite(power_net)
    frequency, power_net, power_err = frequency[usable], power_net[usable], power_err[usable]
    if len(frequency) < 4:
        return None
    log_f = np.log10(frequency)
    log_p = np.log10(power_net)
    sigma = power_err / (power_net * np.log(10.0))
    log_f0 = float(np.average(log_f, weights=1.0 / sigma ** 2))
    slope, intercept = np.polyfit(log_f - log_f0, log_p, 1, w=1.0 / sigma)
    alpha = float(-slope)
    # Covariance from a linear weighted least-squares fit.
    design = np.column_stack([log_f - log_f0, np.ones_like(log_f)])
    try:
        covariance = np.linalg.inv(design.T @ (design / sigma[:, None] ** 2))
        alpha_err = float(np.sqrt(covariance[0, 0]))
    except np.linalg.LinAlgError:
        alpha_err = np.nan
    model = 10 ** (intercept + slope * (log_f - log_f0))
    chi2 = float(np.sum(((log_p - np.log10(model)) / sigma) ** 2))
    return {
        "alpha": alpha,
        "alpha_err": alpha_err,
        "p0": float(10 ** intercept),
        "f0": 10 ** log_f0,
        "f_min": float(frequency[0]),
        "f_max": float(frequency[-1]),
        "chi2": chi2,
        "dof": int(len(frequency) - 2),
        "n": int(len(frequency)),
    }


def _broken(log_f, log_a, alpha1, alpha2, log_fb):
    f_ratio = 10 ** (log_f - log_fb)
    sharpness = 2.0
    bending = (alpha1 - alpha2) / sharpness * np.log10(1.0 + f_ratio ** sharpness)
    return log_a - alpha1 * (log_f - log_fb) + bending


def fit_broken(frequency, power_net, power_err):
    usable = (power_net > 0) & (power_err > 0) & np.isfinite(power_net)
    frequency, power_net, power_err = frequency[usable], power_net[usable], power_err[usable]
    if len(frequency) < 8 or frequency[-1] / frequency[0] < 8:
        return None
    log_f = np.log10(frequency)
    log_p = np.log10(power_net)
    sigma = power_err / (power_net * np.log(10.0))
    log_fb0 = float(np.median(log_f))
    guess = [float(np.median(log_p)), 1.0, 1.8, log_fb0]
    lower = [-2.0, 0.0, 0.2, log_f[0] + 0.15]
    upper = [8.0, 3.5, 4.5, log_f[-1] - 0.15]
    try:
        fitted, covariance = curve_fit(
            _broken, log_f, log_p, p0=guess, sigma=sigma, absolute_sigma=True,
            bounds=(lower, upper), maxfev=20000,
        )
    except (RuntimeError, ValueError):
        return None
    model = _broken(log_f, *fitted)
    chi2 = float(np.sum(((log_p - model) / sigma) ** 2))
    errors = np.sqrt(np.diag(covariance))
    fb = 10 ** float(fitted[3])
    interior = frequency[1] * 1.5 < fb < frequency[-2] / 1.5
    return {
        "alpha1": float(fitted[1]),
        "alpha1_err": float(errors[1]),
        "alpha2": float(fitted[2]),
        "alpha2_err": float(errors[2]),
        "f_break": fb,
        "f_break_err": float(fb * np.log(10.0) * errors[3]),
        "chi2": chi2,
        "dof": int(len(frequency) - 4),
        "interior": bool(interior and fitted[2] > fitted[1]),
    }


def analyze(burst, paths):
    detectors = [read_detector(path) for path in paths]
    summed = select_and_sum(detectors)
    start, stop = emission_window(summed)
    frequency, power, sum_var = periodogram(summed, start, stop)
    rebinned = log_rebin(frequency, power)
    net = rebinned["P"] - 2.0
    duration = float(summed["mid"][stop - 1] - summed["mid"][start])
    net_counts = float(np.sum(summed["net_rate"][start:stop]) * summed["dt"])
    return {
        **burst,
        "summed": summed,
        "window": (start, stop),
        "duration_obs": duration,
        "duration_rest": duration / (1.0 + burst["z"]),
        "net_counts": net_counts,
        "sum_var": sum_var,
        "f_obs": rebinned["f"],
        "f_lo": rebinned["f_lo"],
        "f_hi": rebinned["f_hi"],
        "P": rebinned["P"],
        "P_err": rebinned["P_err"],
        "P_net": net,
        "n_modes": rebinned["n"],
        "f_rest": rebinned["f"] * (1.0 + burst["z"]),
    }


def significant(result):
    keep = (result["P_net"] > result["P_err"]) & (result["n_modes"] >= 3)
    return keep


def common_rest_band(results):
    lows, highs = [], []
    for result in results:
        frequency = result["f_rest"][significant(result)]
        if len(frequency) < 4:
            continue
        lows.append(float(frequency[0]))
        highs.append(float(frequency[-1]))
    if not lows:
        raise RuntimeError("No burst has a significant power spectrum")
    low, high = max(lows), min(highs)
    if high <= low * 1.5:
        # Fall back to the band most of the bursts reach, rather than an empty overlap.
        low, high = float(np.median(lows)), float(np.median(highs))
    return low, high


def attach_fits(results, band):
    low, high = band
    for result in results:
        rest = result["f_rest"]
        own = significant(result)
        full = fit_powerlaw(rest[own], result["P_net"][own], result["P_err"][own])
        common = (rest >= low) & (rest <= high) & own
        shared = fit_powerlaw(rest[common], result["P_net"][common], result["P_err"][common])
        # Observer-frame index above the ~0.05 Hz break reported for the GBM average.
        observer = (result["f_obs"] >= 0.05) & (result["f_obs"] <= 2.0) & own
        obs_fit = fit_powerlaw(result["f_obs"][observer], result["P_net"][observer], result["P_err"][observer])
        broken = fit_broken(rest[own], result["P_net"][own], result["P_err"][own])
        prefer_break = False
        if broken and broken["interior"] and full is not None:
            # Two extra parameters. Require a clear improvement and a steeper high-frequency index.
            delta = full["chi2"] - broken["chi2"]
            relative = broken["f_break_err"] / broken["f_break"] if broken["f_break"] else np.inf
            # A break whose frequency is uncertain by a factor of two is not a measurement.
            prefer_break = (
                delta > 6.0
                and broken["alpha2"] > broken["alpha1"] + 0.2
                and np.isfinite(relative)
                and relative < 0.5
            )
        def inflate(fit):
            if fit and fit["dof"] > 0 and fit["chi2"] > fit["dof"]:
                fit["alpha_err"] *= float(np.sqrt(fit["chi2"] / fit["dof"]))
            return fit

        result["fit_full"] = inflate(full)
        result["fit_common"] = inflate(shared)
        result["fit_obs"] = inflate(obs_fit)
        result["fit_broken"] = broken if prefer_break else None
        result["fit_broken_raw"] = broken


def _format_alpha(fit):
    if fit is None or not np.isfinite(fit["alpha_err"]):
        return "—"
    return rf"{fit['alpha']:.2f} $\pm$ {fit['alpha_err']:.2f}"


def plot_spectra(results, band, path):
    """One rest-frame panel, sized for a single column (half the text width)."""
    low, high = band
    # 3.4 in matches the column figures in the LAT note, which are included at \columnwidth.
    style = {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 5.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "savefig.bbox": "tight",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.4, 3.15))
        xlim = (low / 1.4, high * 1.4)
        for result in results:
            frequency = result["f_rest"]
            fit = result["fit_common"]
            in_band = (frequency >= low) & (frequency <= high)
            keep = significant(result) & (frequency > 0)
            if fit is None:
                usable = keep & in_band
                scale = np.exp(np.mean(np.log(result["P_net"][usable]))) if np.any(usable) else 1.0
                label = result["name"]
            else:
                # Normalize by the power-law amplitude at the fit pivot so the slope is the shape.
                log_f = np.log10(frequency[keep])
                log_p = np.log10(result["P_net"][keep])
                sigma = result["P_err"][keep] / (result["P_net"][keep] * np.log(10))
                pivot = np.log10(fit["f0"])
                _slope, intercept = np.polyfit(log_f - pivot, log_p, 1, w=1.0 / sigma)
                scale = 10 ** intercept
                label = rf"GRB {result['name']}  $\alpha={fit['alpha']:.2f}\pm{fit['alpha_err']:.2f}$"
            shown = keep & (result["P_net"] > 0)
            emphasis = result["name"] == "260924A"
            ax.errorbar(
                frequency[shown], result["P_net"][shown] / scale,
                yerr=(result["P_err"][shown] / scale),
                fmt="o", ms=2.6 if emphasis else 2.1, lw=0.7 if emphasis else 0.5,
                color=COLORS[result["name"]], alpha=0.95,
                label=label, zorder=4 if emphasis else 3,
            )
            if fit is not None:
                grid = np.logspace(np.log10(fit["f_min"]), np.log10(fit["f_max"]), 40)
                model = (grid / fit["f0"]) ** (-fit["alpha"])
                ax.plot(grid, model, color=COLORS[result["name"]], lw=1.3 if emphasis else 0.9, zorder=4 if emphasis else 2)
        guide_f = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 20)
        pivot = np.sqrt(xlim[0] * xlim[1])
        ax.plot(guide_f, (guide_f / pivot) ** (-5.0 / 3.0), color="0.55", ls="--", lw=0.7, label=r"$\alpha=5/3$", zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_xlabel(r"Rest-frame frequency (Hz)")
        ax.set_ylabel("Power, scaled to 1 at the pivot")
        ax.legend(loc="lower left", frameon=False, handlelength=1.4, borderpad=0.2, labelspacing=0.25)
        ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.7)
        fig.savefig(path, dpi=200)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)


def plot_lightcurves(results, path):
    fig, axes = plt.subplots(len(results), 1, figsize=(8.4, 11.0), sharex=False)
    for ax, result in zip(axes, results):
        summed = result["summed"]
        start, stop = result["window"]
        time = summed["mid"]
        ax.plot(time, summed["rate"], color=COLORS[result["name"]], lw=0.6, label="NaI sum")
        ax.plot(time, summed["background"], color="0.45", lw=1.0, label="Background fit")
        ax.axvspan(time[start], time[stop - 1], color=COLORS[result["name"]], alpha=0.08, lw=0)
        span = result["duration_obs"]
        pad = max(20.0, 0.25 * span)
        ax.set_xlim(time[start] - pad, time[stop - 1] + pad)
        ax.set_ylabel("counts s$^{-1}$")
        live = result["summed"]["live_fraction"]
        note = "deadtime" if result["summed"]["deadtime"] else f"live {live:.0%}"
        detectors = "+".join(result["summed"]["detectors"])
        ax.text(
            0.01, 0.86,
            f"GRB {result['name']}   z={result['z']:.3f}   {detectors}   {note}\n"
            f"window {result['duration_obs']:.0f} s observer, {result['duration_rest']:.0f} s rest",
            transform=ax.transAxes, fontsize=8, va="top",
        )
    axes[0].legend(fontsize=8, loc="upper right", frameon=False)
    axes[-1].set_xlabel("Time since GBM trigger (s)")
    fig.suptitle("Light curves that enter the Fourier transform", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_tables(results, band):
    OUT.mkdir(parents=True, exist_ok=True)
    spectral_lines = ["burst,frame,f_Hz,f_lo,f_hi,P_leahy,P_err,P_net,n_modes"]
    for result in results:
        for frame, frequency in (("observer", result["f_obs"]), ("rest", result["f_rest"])):
            scale = (1.0 + result["z"]) if frame == "rest" else 1.0
            for f, lo, hi, p, err, net, modes in zip(
                frequency, result["f_lo"] * scale, result["f_hi"] * scale,
                result["P"], result["P_err"], result["P_net"], result["n_modes"],
            ):
                spectral_lines.append(
                    f"{result['name']},{frame},{f:.6e},{lo:.6e},{hi:.6e},{p:.6e},{err:.6e},{net:.6e},{int(modes)}"
                )
    (OUT / "pds_binned.csv").write_text("\n".join(spectral_lines) + "\n")

    header = (
        "burst,trigger,z,eiso_1e52,detectors,saturated_skipped,deadtime_limited,"
        "dt_s,emin_keV,emax_keV,t_start_s,t_stop_s,duration_obs_s,duration_rest_s,"
        "net_counts,min_livetime_fraction,background_order,"
        "alpha_common_rest,alpha_common_err,common_fmin_Hz,common_fmax_Hz,common_chi2,common_dof,"
        "alpha_full_rest,alpha_full_err,full_fmin_Hz,full_fmax_Hz,"
        "alpha_obs_0.05_2Hz,alpha_obs_err,"
        "break_detected,f_break_rest_Hz,f_break_err,alpha_low,alpha_high"
    )
    rows = [header]
    low, high = band
    for result in results:
        summed = result["summed"]
        start, stop = result["window"]
        common, full, obs = result["fit_common"], result["fit_full"], result["fit_obs"]
        broken = result["fit_broken"]

        def val(fit, key, fmt=".4f"):
            if fit is None or fit.get(key) is None or not np.isfinite(fit[key]):
                return ""
            return format(fit[key], fmt)

        rows.append(",".join([
            result["name"], result["trigger"], f"{result['z']:.4f}", f"{result['eiso']:.2f}",
            "+".join(summed["detectors"]),
            "+".join(summed["rejected_saturated"]),
            "yes" if summed["deadtime"] else "no",
            f"{summed['dt']:.3f}", f"{summed['energy'][0]:.1f}", f"{summed['energy'][1]:.1f}",
            f"{summed['mid'][start]:.3f}", f"{summed['mid'][stop - 1]:.3f}",
            f"{result['duration_obs']:.2f}", f"{result['duration_rest']:.2f}",
            f"{result['net_counts']:.1f}", f"{summed['live_fraction']:.3f}",
            str(summed["background_order"]),
            val(common, "alpha", ".3f"), val(common, "alpha_err", ".3f"),
            f"{low:.4f}", f"{high:.4f}",
            val(common, "chi2", ".2f"), val(common, "dof", ".0f"),
            val(full, "alpha", ".3f"), val(full, "alpha_err", ".3f"),
            val(full, "f_min", ".4f"), val(full, "f_max", ".4f"),
            val(obs, "alpha", ".3f"), val(obs, "alpha_err", ".3f"),
            "yes" if broken else "no",
            f"{broken['f_break']:.4f}" if broken else "",
            f"{broken['f_break_err']:.4f}" if broken else "",
            f"{broken['alpha1']:.3f}" if broken else "",
            f"{broken['alpha2']:.3f}" if broken else "",
        ]))
    (OUT / "pds_fits.csv").write_text("\n".join(rows) + "\n")


def _clip_interval(summed, t_lo, t_hi):
    """Index range of bins whose centres lie in [t_lo, t_hi]."""
    mid = summed["mid"]
    start = int(np.searchsorted(mid, t_lo, side="left"))
    stop = int(np.searchsorted(mid, t_hi, side="right"))
    stop = min(stop, len(mid))
    if stop - start < 64:
        return None
    return start, stop


def active_runs(summed, sigma=5.0, gap_s=8.0, min_duration=10.0):
    """Contiguous stretches where the 1 s net rate exceeds `sigma`.

    A gap longer than `gap_s` starts a new stretch, so a quiescent interval
    is not folded into the power spectrum of the pulses on either side.
    """
    dt = summed["dt"]
    net = summed["net_rate"]
    noise = np.sqrt(np.maximum(summed["var_rate"], 0.0))
    box = max(1, int(round(1.0 / dt)))
    kernel = np.ones(box) / box
    smooth = np.convolve(net, kernel, mode="same")
    smooth_noise = np.maximum(np.convolve(noise, kernel, mode="same") / np.sqrt(box), 1e-6)
    above = smooth > sigma * smooth_noise
    idx = np.flatnonzero(above)
    if len(idx) == 0:
        return []
    gap = max(1, int(round(gap_s / dt)))
    breaks = np.where(np.diff(idx) > gap)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    stops = np.r_[idx[breaks], idx[-1]]
    runs = []
    for start, stop in zip(starts, stops):
        if (stop - start) * dt >= min_duration:
            runs.append((int(start), int(stop) + 1))
    return runs


def _n_slices(duration, redshift):
    """How many equal-time pieces a segment of this length can support."""
    t_rest = duration / (1.0 + redshift)
    n = int(np.clip(round(t_rest / TARGET_REST_SLICE), 1, MAX_SLICES))
    while n > 1 and t_rest / n < MIN_REST_SLICE:
        n -= 1
    return n


def measure_interval(summed, redshift, start, stop, band):
    """Log-rebinned rest-frame spectrum of one time slice, and its power-law fit.

    The fit is kept only when at least ``MIN_FIT_BINS`` significant bins span
    a factor ``MIN_FIT_SPAN`` in frequency. A short or faint slice then
    contributes no index rather than a slope fitted to two bins.
    """
    if stop - start < 64:
        return None
    try:
        frequency, power, _ = periodogram(summed, start, stop)
        rebinned = log_rebin(frequency, power)
    except RuntimeError:
        return None
    net = rebinned["P"] - 2.0
    f_rest = rebinned["f"] * (1.0 + redshift)
    keep = (
        (net > rebinned["P_err"])
        & (rebinned["n"] >= 3)
        & (f_rest >= band[0])
        & (f_rest <= band[1])
    )
    fit = fit_powerlaw(f_rest[keep], net[keep], rebinned["P_err"][keep])
    if fit is not None and fit["dof"] > 0 and fit["chi2"] > fit["dof"]:
        fit["alpha_err"] *= float(np.sqrt(fit["chi2"] / fit["dof"]))
    ok = (
        fit is not None
        and fit["n"] >= MIN_FIT_BINS
        and fit["f_max"] >= MIN_FIT_SPAN * fit["f_min"]
        and np.isfinite(fit["alpha_err"])
    )
    t_lo = float(summed["mid"][start])
    t_hi = float(summed["mid"][stop - 1])
    return {
        "t_lo": t_lo,
        "t_hi": t_hi,
        "t_mid": 0.5 * (t_lo + t_hi),
        "net_counts": float(np.sum(summed["net_rate"][start:stop]) * summed["dt"]),
        "f_rest": f_rest,
        "P_net": net,
        "P_err": rebinned["P_err"],
        "fit": fit if ok else None,
    }


def _segment_slices(summed, redshift, start, stop, band):
    """Equal-time slices of one active segment.

    The finest split that still leaves two thirds of the slices with a
    usable fit is kept. Fainter bursts therefore get longer slices, and a
    slice that never rises above the noise is left out.
    """
    mid = summed["mid"]
    duration = float(mid[stop - 1] - mid[start])
    n = _n_slices(duration, redshift)
    kept = []
    while n >= 1:
        edges = np.linspace(mid[start], mid[stop - 1], n + 1)
        indices = [int(np.searchsorted(mid, edge, side="left")) for edge in edges]
        indices[0] = start
        indices[-1] = stop
        measured = []
        for left, right in zip(indices[:-1], indices[1:]):
            row = measure_interval(summed, redshift, left, right, band)
            if row is not None:
                measured.append(row)
        n_ok = sum(row["fit"] is not None for row in measured)
        if n == 1 or n_ok * 3 >= n * 2:
            kept = [row for row in measured if row["fit"] is not None]
            break
        n -= 1
    return kept


def emission_segments(result):
    """Time segments to slice. GRB 260924A uses its two GBM episodes."""
    summed = result["summed"]
    if result["name"] == "260924A":
        segments = []
        for label, t_lo, t_hi in EPISODES_260924A:
            clipped = _clip_interval(summed, t_lo, t_hi)
            if clipped is not None:
                segments.append((label, clipped[0], clipped[1]))
        return segments
    return [(str(i + 1), start, stop) for i, (start, stop) in enumerate(active_runs(summed))]


def time_resolved(result, band):
    """Power-law index in successive slices of each active segment."""
    summed = result["summed"]
    rows = []
    for label, start, stop in emission_segments(result):
        for row in _segment_slices(summed, result["z"], start, stop, band):
            row["segment"] = label
            rows.append(row)
    rows.sort(key=lambda row: row["t_mid"])
    return rows


def intervals_260924A():
    """Episode A, the quiescent gap, and episode B, in time order."""
    episode_a, episode_b = EPISODES_260924A
    return (episode_a, ("Q", episode_a[2], episode_b[1]), episode_b)


def episode_spectra(result, band):
    """Spectra of GBM episodes A and B and of the quiescent gap between them.

    The gap is kept even when no power law is significant. Its net counts are
    small, and the plot then shows that spectrum as upper limits.
    """
    summed = result["summed"]
    rows = []
    for label, t_lo, t_hi in intervals_260924A():
        clipped = _clip_interval(summed, t_lo, t_hi)
        if clipped is None:
            continue
        row = measure_interval(summed, result["z"], clipped[0], clipped[1], band)
        if row is None:
            continue
        if label != "Q" and row["fit"] is None:
            continue
        row["segment"] = label
        rows.append(row)
    return rows


def _smooth_rate(summed, seconds=0.5):
    box = max(1, int(round(seconds / summed["dt"])))
    kernel = np.ones(box) / box
    return np.convolve(summed["net_rate"], kernel, mode="same")


def _scaled_spectrum(row, pivot):
    """Noise-subtracted power divided by the fitted power at `pivot`."""
    fit = row["fit"]
    f_rest, power, err = row["f_rest"], row["P_net"], row["P_err"]
    model_pivot = fit["p0"] * (pivot / fit["f0"]) ** (-fit["alpha"])
    keep = (power > 0) & (f_rest >= fit["f_min"]) & (f_rest <= fit["f_max"])
    scale = model_pivot if model_pivot > 0 else 1.0
    return f_rest[keep], power[keep] / scale, err[keep] / scale


def _style():
    return {
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        "savefig.bbox": "tight",
    }


def _save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def _fmt_t(t):
    return f"{t:.1f}".rstrip("0").rstrip(".")


def spectral_bin_spectra(result, band):
    """Spectra of the six spectral bins and of the quiescent gap between 5 and 6.

    A bin is kept even when the power law is not significant, so every interval
    on the light curve has a panel.
    """
    summed = result["summed"]
    rows = []
    for label, t_lo, t_hi in SPECTRAL_BINS_260924A:
        clipped = _clip_interval(summed, t_lo, t_hi)
        if clipped is None:
            continue
        row = measure_interval(summed, result["z"], clipped[0], clipped[1], band)
        if row is None:
            continue
        row["segment"] = label
        row["t_lo"] = t_lo
        row["t_hi"] = t_hi
        row["t_mid"] = 0.5 * (t_lo + t_hi)
        rows.append(row)
    return rows


def plot_260924A_intervals(result, _rows, band, path):
    """Light curve and power spectrum of each spectral time bin of GRB 260924A.

    The six bins are the joint GBM/LAT/BAT/XRT intervals. The quiescent gap
    between bins 5 and 6 is the panel with no power-law fit.
    """
    rows = spectral_bin_spectra(result, band)
    if not rows:
        return
    summed = result["summed"]
    # Seven panels: bins 1–4 on the first row, then bin 5, the gap and bin 6.
    ncols = 4 if len(rows) > 6 else (3 if len(rows) > 3 else len(rows))
    nrows = int(np.ceil(len(rows) / ncols))
    pivot = float(np.sqrt(band[0] * band[1]))
    fitted_powers = [_pivot_power(row["fit"], pivot) for row in rows if row["fit"] is not None]
    gap_scale = float(np.exp(np.mean(np.log(fitted_powers)))) if fitted_powers else 1.0
    cmap = plt.get_cmap("plasma")
    t_mid = np.array([row["t_mid"] for row in rows])
    span = max(float(t_mid.max() - t_mid.min()), 1.0)
    colors = [cmap(0.12 + 0.76 * (t - t_mid.min()) / span) for t in t_mid]
    with plt.rc_context(_style()):
        fig = plt.figure(figsize=(2.55 * ncols, 2.05 * nrows + 2.05))
        grid = fig.add_gridspec(
            nrows + 1, ncols, height_ratios=[1.05] + [1.0] * nrows,
            hspace=0.32, wspace=0.18 if ncols > 3 else 0.06,
        )
        ax_lc = fig.add_subplot(grid[0, :])
        time = summed["mid"]
        smooth = _smooth_rate(summed, 1.0)
        show = (time > -20.0) & (time < 450.0)
        ax_lc.plot(time[show], smooth[show], color="0.25", lw=0.7)
        for row, color in zip(rows, colors):
            ax_lc.axvspan(row["t_lo"], row["t_hi"], color=color, alpha=0.35, lw=0)
        peak = float(np.max(smooth[show]))
        ax_lc.set_ylim(-0.04 * peak, 1.28 * peak)
        label_at = ax_lc.get_xaxis_transform()
        for row, color in zip(rows, colors):
            name = "Q" if row["segment"] == "Q" else row["segment"]
            red, green, blue = matplotlib.colors.to_rgb(color)
            ax_lc.text(
                row["t_mid"], 0.97, name,
                transform=label_at, ha="center", va="top", fontsize=8,
                color=(0.55 * red, 0.55 * green, 0.55 * blue),
            )
        ax_lc.set_xlim(-20.0, 420.0)
        ax_lc.set_xlabel("Time since GBM trigger (s)")
        ax_lc.set_ylabel("counts s$^{-1}$")
        ax_lc.set_title("GRB 260924A")
        axes = []
        for i in range(nrows * ncols):
            ax = fig.add_subplot(grid[1 + i // ncols, i % ncols], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
            axes.append(ax)
            if i >= len(rows):
                ax.set_visible(False)
                continue
            row, color = rows[i], colors[i]
            fit = row["fit"]
            name = "Quiescent" if row["segment"] == "Q" else f"Bin {row['segment']}"
            span = f"{_fmt_t(row['t_lo'])}–{_fmt_t(row['t_hi'])} s"
            if fit is None:
                _plot_quiescent_spectrum(ax, row, band, gap_scale, color, ms=2.4)
                caption = f"{name}\n{span}\nno significant power"
            else:
                freq, power, err = _scaled_spectrum(row, pivot)
                ax.errorbar(freq, power, yerr=err, fmt="o", ms=2.4, lw=0.6, color=color)
                grid_f = np.logspace(np.log10(fit["f_min"]), np.log10(fit["f_max"]), 40)
                ax.plot(grid_f, (grid_f / pivot) ** (-fit["alpha"]), color=color, lw=1.2)
                caption = (
                    f"{name}\n{span}\n"
                    + rf"$\alpha={fit['alpha']:.2f}\pm{fit['alpha_err']:.2f}$"
                )
            ax.text(
                0.96, 0.95, caption,
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=color,
            )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.tick_params(labelleft=(i % ncols == 0), labelbottom=(i // ncols == nrows - 1))
            if i // ncols == nrows - 1:
                ax.set_xlabel("Rest-frame frequency (Hz)")
            if i % ncols == 0:
                ax.set_ylabel(r"$P/P_{\rm pivot}$")
            ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.7)
        axes[0].set_xlim(band[0] / 1.5, band[1] * 1.4)
        fig.align_ylabels()
        _save(fig, path)


def _pivot_power(fit, pivot):
    """Fitted noise-subtracted power at `pivot`."""
    return fit["p0"] * (pivot / fit["f0"]) ** (-fit["alpha"])


def _plot_quiescent_spectrum(ax, row, band, scale, color, ms=3.0):
    """Gap spectrum in the same units as the episodes.

    Bins above the noise are points. Every other bin is a 1-sigma upper
    limit, because the noise-subtracted power is consistent with zero.
    """
    frequency, power, err = row["f_rest"], row["P_net"], row["P_err"]
    shown = (
        (frequency >= band[0]) & (frequency <= band[1])
        & np.isfinite(power) & np.isfinite(err) & (err > 0)
    )
    detect = shown & (power > err)
    limit = shown & ~detect
    label = f"Quiescent: {row['t_lo']:.0f}–{row['t_hi']:.0f} s\nno significant power"
    labelled = False
    if np.any(limit):
        upper = (np.maximum(power[limit], 0.0) + err[limit]) / scale
        ax.errorbar(
            frequency[limit], upper, yerr=0.28 * upper, uplims=True, fmt="none",
            elinewidth=0.8, color=color, label=label, zorder=3,
        )
        labelled = True
    if np.any(detect):
        y = power[detect] / scale
        yerr = err[detect] / scale
        lower = np.minimum(yerr, 0.75 * y)
        ax.errorbar(
            frequency[detect], y, yerr=np.vstack([lower, yerr]),
            fmt="o", ms=ms, lw=0.7, color=color, label=None if labelled else label, zorder=4,
        )


def plot_260924A_episodes(result, rows, band, path):
    """Power spectra of GBM episodes A and B, and of the quiescent gap."""
    if sum(row["segment"] in ("A", "B") and row["fit"] is not None for row in rows) < 2:
        return
    summed = result["summed"]
    colors = {"A": COLORS["260924A"], "B": "#0072B2", "Q": "#D55E00"}
    names = {"A": "Episode A", "B": "Episode B", "Q": "Quiescent"}
    pivot = float(np.sqrt(band[0] * band[1]))
    fitted_powers = [_pivot_power(row["fit"], pivot) for row in rows if row["fit"] is not None]
    # The gap has no power-law amplitude. Divide it by the episodes' power at
    # the pivot so its limits sit on the same scale as the two fitted spectra.
    gap_scale = float(np.exp(np.mean(np.log(fitted_powers))))
    with plt.rc_context(_style()):
        fig, (ax_lc, ax) = plt.subplots(
            2, 1, figsize=(6.4, 6.4), gridspec_kw={"height_ratios": [1.0, 1.45]},
        )
        time = summed["mid"]
        smooth = _smooth_rate(summed, 1.0)
        show = (time > -20.0) & (time < 450.0)
        ax_lc.plot(time[show], smooth[show], color="0.25", lw=0.8)
        for row in rows:
            color = colors[row["segment"]]
            ax_lc.axvspan(row["t_lo"], row["t_hi"], color=color, alpha=0.18, lw=0)
            fit = row["fit"]
            if fit is None:
                _plot_quiescent_spectrum(ax, row, band, gap_scale, color)
                continue
            freq, power, err = _scaled_spectrum(row, pivot)
            label = (
                f"{names[row['segment']]}: {row['t_lo']:.0f}–{row['t_hi']:.0f} s\n"
                + rf"$\alpha={fit['alpha']:.2f}\pm{fit['alpha_err']:.2f}$"
            )
            ax.errorbar(freq, power, yerr=err, fmt="o", ms=3.0, lw=0.7, color=color, label=label, zorder=3)
            grid_f = np.logspace(np.log10(fit["f_min"]), np.log10(fit["f_max"]), 40)
            ax.plot(grid_f, (grid_f / pivot) ** (-fit["alpha"]), color=color, lw=1.3, zorder=2)
        peak = float(np.max(smooth[show]))
        ax_lc.set_ylim(-0.04 * peak, 1.32 * peak)
        label_at = ax_lc.get_xaxis_transform()
        for row in rows:
            ax_lc.text(
                row["t_mid"], 0.97, names[row["segment"]],
                transform=label_at, ha="center", va="top", fontsize=8, color=colors[row["segment"]],
            )
        ax_lc.set_xlim(-15.0, 430.0)
        ax_lc.set_xlabel("Time since GBM trigger (s)")
        ax_lc.set_ylabel("counts s$^{-1}$")
        ax_lc.set_title("GRB 260924A")
        guide = np.logspace(np.log10(band[0] / 1.3), np.log10(band[1] * 1.3), 20)
        ax.plot(guide, (guide / pivot) ** (-5.0 / 3.0), color="0.55", ls="--", lw=0.8, label=r"$\alpha=5/3$", zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(band[0] / 1.5, band[1] * 1.4)
        ax.set_xlabel("Rest-frame frequency (Hz)")
        ax.set_ylabel("Power, scaled to 1 at the pivot")
        ax.legend(frameon=False, loc="upper right", handlelength=1.4)
        ax.grid(True, which="both", ls=":", lw=0.4, alpha=0.7)
        fig.tight_layout()
        _save(fig, path)


def plot_index_evolution(results, resolved, _episodes, band, path):
    """Power-law index against time for GRB 260924A and the energetic sample."""
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(3, 2, figsize=(8.6, 8.4), sharey=True)
        alphas = [
            row["fit"]["alpha"] + sign * row["fit"]["alpha_err"]
            for rows in resolved.values()
            for row in rows
            for sign in (-1.0, 1.0)
        ]
        if not alphas:
            plt.close(fig)
            return
        low = min(0.3, min(alphas) - 0.15)
        high = max(alphas) + 0.25
        for ax, result in zip(axes.ravel(), results):
            rows = resolved[result["name"]]
            summed = result["summed"]
            time = summed["mid"]
            smooth = _smooth_rate(summed, 1.0)
            if rows:
                t0 = min(row["t_lo"] for row in rows)
                t1 = max(row["t_hi"] for row in rows)
            else:
                start, stop = result["window"]
                t0, t1 = float(time[start]), float(time[stop - 1])
            pad = max(5.0, 0.08 * (t1 - t0))
            show = (time >= t0 - pad) & (time <= t1 + pad)
            twin = ax.twinx()
            twin.plot(time[show], smooth[show], color=COLORS[result["name"]], lw=0.7, alpha=0.28)
            twin.set_ylim(bottom=min(0.0, float(np.min(smooth[show]))))
            twin.tick_params(labelsize=7)
            if ax in axes[:, -1]:
                twin.set_ylabel("counts s$^{-1}$", fontsize=8)
            else:
                twin.set_yticklabels([])
            full = measure_interval(summed, result["z"], result["window"][0], result["window"][1], band)
            if full is not None and full["fit"] is not None:
                ax.axhline(full["fit"]["alpha"], color="0.45", ls="--", lw=0.8, zorder=1)
            if rows:
                t = np.array([row["t_mid"] for row in rows])
                y = np.array([row["fit"]["alpha"] for row in rows])
                yerr = np.array([row["fit"]["alpha_err"] for row in rows])
                xerr = np.array([(row["t_hi"] - row["t_lo"]) / 2.0 for row in rows])
                ax.errorbar(
                    t, y, yerr=yerr, xerr=xerr, fmt="o", ms=4.5, lw=0.9, capsize=2,
                    color=COLORS[result["name"]], zorder=3,
                )
            ax.set_xlim(t0 - pad, t1 + pad)
            ax.set_ylim(low, high)
            ax.set_title(f"GRB {result['name']}   z = {result['z']:.2f}", fontsize=9, loc="left")
            ax.grid(True, ls=":", lw=0.4, alpha=0.7)
        for ax in axes[-1, :]:
            ax.set_xlabel("Time since GBM trigger (s)")
        for ax in axes[:, 0]:
            ax.set_ylabel(r"Power-law index $\alpha$")
        axes[0, 0].plot([], [], color="0.45", ls="--", lw=0.8, label="Whole emission window")
        axes[0, 0].legend(frameon=False, fontsize=7, loc="lower left")
        fig.tight_layout()
        _save(fig, path)


def write_time_resolved(results, resolved, episodes, band, full_fits):
    lines = [
        "burst,kind,segment,t_lo_s,t_hi_s,t_mid_s,alpha,alpha_err,chi2,dof,n_bins,"
        "f_min_Hz,f_max_Hz,net_counts,fit_band_lo_Hz,fit_band_hi_Hz"
    ]

    def add(name, kind, segment, row):
        fit = row["fit"]
        if fit is None:
            return
        lines.append(",".join([
            name, kind, segment,
            f"{row['t_lo']:.3f}", f"{row['t_hi']:.3f}", f"{row['t_mid']:.3f}",
            f"{fit['alpha']:.4f}", f"{fit['alpha_err']:.4f}",
            f"{fit['chi2']:.2f}", str(fit["dof"]), str(fit["n"]),
            f"{fit['f_min']:.4f}", f"{fit['f_max']:.4f}",
            f"{row['net_counts']:.1f}",
            f"{band[0]:.4f}", f"{band[1]:.4f}",
        ]))

    for result in results:
        full = full_fits.get(result["name"])
        if full is not None:
            add(result["name"], "window", "all", full)
        for row in resolved[result["name"]]:
            add(result["name"], "slice", row["segment"], row)
    for row in episodes:
        kind = "quiescent" if row["segment"] == "Q" else "episode"
        add("260924A", kind, row["segment"], row)
    (OUT / "pds_time_resolved.csv").write_text("\n".join(lines) + "\n")


def self_test():
    """Poisson noise must sit at Leahy power 2, and a f^-1.7 series must fit near 1.7."""
    rng = np.random.default_rng(7)
    counts = rng.poisson(80.0, size=8192).astype(float)
    centered = counts - counts.mean()
    transform = np.fft.rfft(centered)
    power = 2.0 * np.abs(transform[1:-1]) ** 2 / counts.sum()
    noise = float(np.mean(power))
    if not 1.9 < noise < 2.1:
        raise RuntimeError(f"Leahy noise self-test gave {noise:.3f}, expected 2")

    n = 8192
    dt = 0.064
    frequency = np.fft.rfftfreq(n, dt)
    alpha = 1.70
    amplitude = np.zeros_like(frequency)
    amplitude[1:] = frequency[1:] ** (-alpha / 2.0)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=len(frequency))
    phase[0] = 0.0
    series = np.fft.irfft(amplitude * np.exp(1j * phase), n=n)
    series = series - series.mean()
    transform = np.fft.rfft(series)
    # Any constant variance puts the same factor into every frequency, so the slope is unchanged.
    raw = np.abs(transform[1:-1]) ** 2
    freq = frequency[1:-1]
    rebinned = log_rebin(freq, raw)
    fitted = fit_powerlaw(rebinned["f"], rebinned["P"], rebinned["P_err"])
    if fitted is None or abs(fitted["alpha"] - alpha) > 0.12:
        got = None if fitted is None else fitted["alpha"]
        raise RuntimeError(f"Slope self-test recovered {got}, expected {alpha}")
    print(f"Self-test: Leahy noise {noise:.3f}, recovered slope {fitted['alpha']:.3f} (input {alpha})")


def main():
    self_test()
    DATA.mkdir(parents=True, exist_ok=True)
    print("Downloading NaI CTIME files")
    paths = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download_burst, burst): burst["name"] for burst in BURSTS}
        for future in as_completed(futures):
            name = futures[future]
            paths[name] = future.result()
            print(f"  {name}: {len(paths[name])} detectors on disk")
    results = []
    for burst in BURSTS:
        print(f"Analyzing GRB {burst['name']}")
        result = analyze(burst, paths[burst["name"]])
        summed = result["summed"]
        print(
            f"  detectors {','.join(summed['detectors'])}  "
            f"skipped saturated {','.join(summed['rejected_saturated']) or '—'}  "
            f"live {summed['live_fraction']:.0%}  dt {summed['dt']} s  "
            f"window {result['duration_obs']:.1f} s  net counts {result['net_counts']:.0f}"
        )
        results.append(result)
    band = common_rest_band(results)
    print(f"Common rest-frame band: {band[0]:.3f}–{band[1]:.3f} Hz")
    attach_fits(results, band)
    for result in results:
        common = result["fit_common"]
        full = result["fit_full"]
        obs = result["fit_obs"]
        broken = result["fit_broken"]
        print(
            f"  GRB {result['name']}: "
            f"common α={None if common is None else round(common['alpha'], 2)} "
            f"± {None if common is None else round(common['alpha_err'], 2)}, "
            f"full-range α={None if full is None else round(full['alpha'], 2)}, "
            f"observer 0.05–2 Hz α={None if obs is None else round(obs['alpha'], 2)}, "
            f"break={'no' if broken is None else round(broken['f_break'], 3)}"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    plot_spectra(results, band, OUT / "pds_comparison.png")
    plot_lightcurves(results, OUT / "lightcurves.png")
    write_tables(results, band)

    evol_band = (EVOL_F_LOW, band[1])
    print(f"Time-resolved rest-frame band: {evol_band[0]:.3f}–{evol_band[1]:.3f} Hz")
    resolved = {}
    full_fits = {}
    for result in results:
        resolved[result["name"]] = time_resolved(result, evol_band)
        full_fits[result["name"]] = measure_interval(
            result["summed"], result["z"], result["window"][0], result["window"][1], evol_band,
        )
        print(f"  GRB {result['name']}: {len(resolved[result['name']])} time slices")
        for row in resolved[result["name"]]:
            fit = row["fit"]
            print(
                f"    {row['t_lo']:.1f}–{row['t_hi']:.1f} s  "
                f"α={fit['alpha']:.2f} ± {fit['alpha_err']:.2f}  "
                f"net counts {row['net_counts']:.0f}"
            )
    target = next(result for result in results if result["name"] == "260924A")
    episodes = episode_spectra(target, evol_band)
    for row in episodes:
        fit = row["fit"]
        name = "Quiescent" if row["segment"] == "Q" else f"Episode {row['segment']}"
        if fit is None:
            print(
                f"  {name}: {row['t_lo']:.1f}–{row['t_hi']:.1f} s  "
                f"no significant power law  net counts {row['net_counts']:.0f}"
            )
        else:
            print(
                f"  {name}: {row['t_lo']:.1f}–{row['t_hi']:.1f} s  "
                f"α={fit['alpha']:.2f} ± {fit['alpha_err']:.2f}"
            )
    plot_260924A_intervals(target, resolved["260924A"], evol_band, OUT / "pds_260924A_intervals.png")
    plot_260924A_episodes(target, episodes, evol_band, OUT / "pds_260924A_episodes.png")
    plot_index_evolution(results, resolved, episodes, evol_band, OUT / "pds_index_evolution.png")
    write_time_resolved(results, resolved, episodes, evol_band, full_fits)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
